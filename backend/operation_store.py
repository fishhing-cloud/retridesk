"""Prepare immutable previews; execute business writes only after confirmation."""

from datetime import datetime, timedelta
import hashlib
import json
from uuid import uuid4

from mysql_db import connect, execute, fetch_all, fetch_one, json_data
from order_store import OrderStore

TYPE_LABELS = {"refund_only": "仅退款", "return_refund": "退货退款", "exchange": "换货", "repair": "维修"}


class OperationStore:
    def prepare(self, user_id, session_id, action, parameters):
        if not user_id or not session_id:
            raise ValueError("缺少用户或会话信息")
        with connect() as db:
            preview, snapshot = self._plan(db, user_id, action, parameters)
            signature = hashlib.sha256(json.dumps(
                {"action": action, "parameters": parameters, "snapshot": snapshot},
                ensure_ascii=False, sort_keys=True,
            ).encode()).hexdigest()
            existing = fetch_one(db,
                "SELECT * FROM pending_operations WHERE user_id=%s AND session_id=%s AND signature=%s "
                "AND status='pending_confirmation' AND expires_at>UTC_TIMESTAMP(6) ORDER BY created_at DESC LIMIT 1",
                (user_id, session_id, signature))
            if existing:
                return self._public(existing)
            operation_id = uuid4().hex
            now = datetime.utcnow()
            execute(db,
                "INSERT INTO pending_operations "
                "(operation_id,user_id,session_id,action,parameters,preview,snapshot,signature,status,created_at,expires_at) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'pending_confirmation',%s,%s)",
                (operation_id, user_id, session_id, action, json.dumps(parameters, ensure_ascii=False),
                 json.dumps(preview, ensure_ascii=False), json.dumps(snapshot, ensure_ascii=False),
                 signature, now, now + timedelta(minutes=15)))
            return self._public(fetch_one(db, "SELECT * FROM pending_operations WHERE operation_id=%s", (operation_id,)))

    def list_operations(self, user_id, session_id):
        with connect() as db:
            execute(db, "UPDATE pending_operations SET status='expired' WHERE user_id=%s AND session_id=%s "
                    "AND status='pending_confirmation' AND expires_at<=UTC_TIMESTAMP(6)", (user_id, session_id))
            return [self._public(row) for row in fetch_all(db,
                "SELECT * FROM pending_operations WHERE user_id=%s AND session_id=%s ORDER BY created_at",
                (user_id, session_id))]

    def decide(self, user_id, session_id, operation_id, confirm):
        # Lock the operation first. A repeated click returns its saved result.
        with connect() as db:
            row = fetch_one(db, "SELECT * FROM pending_operations WHERE operation_id=%s "
                            "AND user_id=%s AND session_id=%s FOR UPDATE", (operation_id, user_id, session_id))
            if row is None:
                raise LookupError("操作不存在或不属于当前会话")
            if row["status"] != "pending_confirmation":
                return self._public(row)
            if row["expires_at"] <= datetime.utcnow():
                execute(db, "UPDATE pending_operations SET status='expired' WHERE operation_id=%s", (operation_id,))
            elif not confirm:
                execute(db, "UPDATE pending_operations SET status='cancelled' WHERE operation_id=%s", (operation_id,))
            else:
                parameters = json.loads(row["parameters"])
                try:
                    # Lock the order before checking quantities to serialize competing applications.
                    current_preview, current_snapshot = self._plan(db, user_id, row["action"], parameters, lock=True)
                    if current_snapshot != json.loads(row["snapshot"]):
                        raise ValueError("订单或申请状态已变化，请重新生成预览并确认")
                except (ValueError, LookupError) as exc:
                    execute(db, "UPDATE pending_operations SET status='invalidated',result=%s WHERE operation_id=%s",
                            (json.dumps({"message": str(exc)}, ensure_ascii=False), operation_id))
                else:
                    result = self._apply(db, row["action"], parameters, current_preview)
                    execute(db, "UPDATE pending_operations SET status='succeeded',result=%s,executed_at=UTC_TIMESTAMP(6) "
                            "WHERE operation_id=%s", (json.dumps(result, ensure_ascii=False), operation_id))
            return self._public(fetch_one(db, "SELECT * FROM pending_operations WHERE operation_id=%s", (operation_id,)))

    @staticmethod
    def _public(row):
        return json_data({
            "operation_id": row["operation_id"], "action": row["action"], "status": row["status"],
            "preview": json.loads(row["preview"]), "result": json.loads(row["result"]) if row["result"] else None,
            "expires_at": row["expires_at"],
        })

    def _plan(self, db, user_id, action, parameters, lock=False):
        if action == "submit_after_sales":
            return self._after_sales_plan(db, user_id, parameters, lock)
        if action == "cancel_after_sales":
            request = fetch_one(db, "SELECT a.*,i.order_id,i.name AS product_name FROM after_sales_requests a "
                                "JOIN order_items i ON i.item_id=a.item_id WHERE a.request_id=%s", (parameters["request_id"],))
            if request is None:
                raise LookupError("售后申请不存在或无权访问")
            order = OrderStore.visible_order(db, user_id, request["order_id"], lock)
            # Re-read after acquiring the order lock.
            request = fetch_one(db, "SELECT * FROM after_sales_requests WHERE request_id=%s"
                                + (" FOR UPDATE" if lock else ""), (parameters["request_id"],))
            if request["status"] != "pending" or request["review_status"] != "pending":
                raise ValueError("仅支持撤销尚未审核的售后申请")
            return {"title": "撤销售后申请", "order_id": order["order_id"],
                    "request_id": request["request_id"], "current_status": "待审核", "expected_status": "已撤销"}, json_data(request)
        if action == "cancel_order":
            order = OrderStore.visible_order(db, user_id, parameters["order_id"], lock)
            if order["status"] != "unpaid" or order["payment_status"] != "unpaid":
                raise ValueError("仅支持直接取消未付款订单；已付款订单请申请仅退款")
            return {"title": "取消未付款订单", "order_id": order["order_id"],
                    "current_status": "未付款", "expected_status": "已取消"}, json_data(order)
        raise ValueError("不支持的操作")

    def _after_sales_plan(self, db, user_id, parameters, lock):
        kind = parameters["type"]
        quantity = parameters["quantity"]
        reason = parameters["reason"]
        if kind not in TYPE_LABELS:
            raise ValueError("请选择仅退款、退货退款、换货或维修")
        if type(quantity) is not int or quantity < 1:
            raise ValueError("申请数量必须是正整数")
        if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 255:
            raise ValueError("请提供1到255字的原因或故障描述")
        item = fetch_one(db, "SELECT * FROM order_items WHERE item_id=%s", (parameters["item_id"],))
        if item is None:
            raise LookupError("订单商品不存在，请先查询订单明细")
        order = OrderStore.visible_order(db, user_id, item["order_id"], lock)
        item = fetch_one(db, "SELECT * FROM order_items WHERE item_id=%s"
                         + (" FOR UPDATE" if lock else ""), (parameters["item_id"],))
        if order["paid_at"] is None or order["status"] == "cancelled":
            raise ValueError("订单尚未付款或已经取消，无法申请售后")
        if kind != "refund_only" and order["delivered_at"] is None:
            raise ValueError("退货、换货和维修需要已签收的商品；未签收可申请仅退款")
        used = fetch_one(db,
            "SELECT COALESCE(SUM(quantity),0) AS quantity FROM after_sales_requests WHERE item_id=%s "
            "AND status NOT IN ('rejected','cancelled') "
            "AND (status IN ('pending','in_progress') OR type IN ('refund_only','return_refund','exchange'))",
            (item["item_id"],))["quantity"]
        if quantity > item["quantity"] - int(used):
            raise ValueError("申请数量超过剩余可申请数量，请先查看已有售后进度")
        gross = item["unit_price_cents"] * quantity
        discount = gross * order["discount_cents"] // order["subtotal_cents"]
        amount = gross - discount if kind in ("refund_only", "return_refund") else 0
        remaining_amount = fetch_one(db,
            "SELECT COALESCE(SUM(a.requested_amount_cents),0) AS amount FROM after_sales_requests a "
            "JOIN order_items i ON i.item_id=a.item_id WHERE i.order_id=%s "
            "AND a.type IN ('refund_only','return_refund') AND a.status NOT IN ('rejected','cancelled')",
            (order["order_id"],))["amount"]
        amount = min(amount, max(0, order["total_cents"] - int(remaining_amount)))
        if kind in ("refund_only", "return_refund") and amount == 0:
            raise ValueError("订单已无可申请退款金额")
        preview = {
            "title": "申请" + TYPE_LABELS[kind], "order_id": order["order_id"], "item_id": item["item_id"],
            "product_name": item["name"], "quantity": quantity, "reason": reason,
            "current_status": order["status"], "expected_status": "售后申请待审核",
            "requested_amount_cents": amount,
            "note": "确认后提交申请，由售后审核资格、运费及最终金额。维修报价与保修范围待检测确认。",
        }
        snapshot = json_data({"order": order, "item": item, "used_quantity": int(used),
                              "reserved_amount": int(remaining_amount), "amount": amount})
        return preview, snapshot

    @staticmethod
    def _apply(db, action, parameters, preview):
        if action == "submit_after_sales":
            item = fetch_one(db, "SELECT * FROM order_items WHERE item_id=%s", (parameters["item_id"],))
            amount = preview["requested_amount_cents"]
            request_id = "AS" + uuid4().hex
            execute(db,
                "INSERT INTO after_sales_requests (request_id,item_id,type,quantity,reason,requested_amount_cents,"
                "review_status,status,return_status,replacement_status,created_at,updated_at) "
                "VALUES (%s,%s,%s,%s,%s,%s,'pending','pending','not_required','not_required',UTC_TIMESTAMP(6),UTC_TIMESTAMP(6))",
                (request_id, item["item_id"], parameters["type"], parameters["quantity"], parameters["reason"], amount))
            execute(db, "INSERT INTO after_sales_events (request_id,stage,description,operator_name,occurred_at) "
                    "VALUES (%s,'submitted','用户确认后提交申请','用户',UTC_TIMESTAMP(6))", (request_id,))
            return {"request_id": request_id, "status": "pending", "message": "售后申请已提交，等待审核"}
        if action == "cancel_after_sales":
            execute(db, "UPDATE after_sales_requests SET status='cancelled',updated_at=UTC_TIMESTAMP(6) WHERE request_id=%s",
                    (parameters["request_id"],))
            execute(db, "INSERT INTO after_sales_events (request_id,stage,description,operator_name,occurred_at) "
                    "VALUES (%s,'cancelled','用户确认撤销申请','用户',UTC_TIMESTAMP(6))", (parameters["request_id"],))
            return {"request_id": parameters["request_id"], "status": "cancelled", "message": "售后申请已撤销"}
        execute(db, "UPDATE orders SET status='cancelled' WHERE order_id=%s", (parameters["order_id"],))
        return {"order_id": parameters["order_id"], "status": "cancelled", "message": "未付款订单已取消"}
