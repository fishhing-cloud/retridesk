"""Read-only business queries against MySQL. Amounts are integer cents."""

from mysql_db import connect, fetch_all, fetch_one, json_data


class OrderStore:
    @staticmethod
    def visible_order(db, user_id, order_id, lock=False):
        order = fetch_one(db, "SELECT * FROM orders WHERE user_id=%s AND order_id=%s"
                          + (" FOR UPDATE" if lock else ""), (user_id, order_id))
        if order is None:
            raise LookupError("订单不存在或当前用户无权访问")
        return order

    def query(self, action, user_id, value=""):
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("需要有效的请求用户身份")
        with connect() as db:
            return json_data(self._query(db, action, user_id, value))

    def _query(self, db, action, user_id, value):
        if action == "list_orders":
            return {"orders": fetch_all(db,
                "SELECT order_id,status,payment_status,total_cents,created_at FROM orders "
                "WHERE user_id=%s ORDER BY created_at DESC,order_id LIMIT 50", (user_id,))}
        if action == "search_products":
            return {"products": fetch_all(db,
                "SELECT sku,name,category,specification,price_cents,inventory,sale_status FROM products "
                "WHERE INSTR(CONCAT(name,category,tags,description),%s)>0 ORDER BY sku LIMIT 10", (value,))}
        if action in ("get_product_detail", "check_inventory"):
            product = fetch_one(db, "SELECT * FROM products WHERE sku=%s", (value,))
            if product is None:
                raise LookupError("未找到该商品，请先搜索商品获取 SKU")
            if action == "check_inventory":
                return {key: product[key] for key in ("sku", "inventory", "sale_status")}
            return product
        if action == "get_promotions":
            return {"promotions": fetch_all(db,
                "SELECT * FROM current_promotions WHERE sku IS NULL OR sku=%s ORDER BY min_spend_cents,promotion_id",
                (value,)), "note": "金额单位分，需满足门槛，每单最多使用一个活动。"}
        if action == "get_delivery_rules":
            return {"routes": fetch_all(db,
                "SELECT * FROM delivery_rules WHERE INSTR(destination_city,%s)>0 "
                "ORDER BY origin_city,destination_city LIMIT 30", (value,))}
        if action == "list_after_sales":
            return {"requests": fetch_all(db,
                "SELECT a.*,i.order_id,i.name AS product_name FROM after_sales_requests a "
                "JOIN order_items i ON i.item_id=a.item_id JOIN orders o ON o.order_id=i.order_id "
                "WHERE o.user_id=%s ORDER BY a.created_at DESC,a.request_id LIMIT 50", (user_id,))}
        order = self.visible_order(db, user_id, value)
        if action == "get_order":
            return order
        if action == "get_order_items":
            return {"order_id": value, "items": fetch_all(db,
                "SELECT item_id,sku,name,quantity,unit_price_cents,customized FROM order_items "
                "WHERE order_id=%s ORDER BY item_id", (value,))}
        if action == "track_shipment":
            return {"order_id": value, "tracking_no": order["tracking_no"],
                    "city": order["receiver_city"], "events": fetch_all(db,
                        "SELECT status,location,description,occurred_at FROM shipment_events "
                        "WHERE order_id=%s ORDER BY occurred_at,event_id", (value,)),
                    "source": "shipment_events", "live_carrier_tracking": False}
        if action == "get_refund_status":
            return {"order_id": value, "refunds": fetch_all(db,
                "SELECT r.*,a.item_id FROM refunds r JOIN after_sales_requests a ON a.request_id=r.request_id "
                "JOIN order_items i ON i.item_id=a.item_id WHERE i.order_id=%s ORDER BY r.requested_at", (value,)),
                "note": "处理成功和到账分别看 status 与 arrived_at。"}
        if action == "get_after_sales_status":
            return {"order_id": value, "requests": fetch_all(db,
                "SELECT a.*,i.name AS product_name FROM after_sales_requests a "
                "JOIN order_items i ON i.item_id=a.item_id WHERE i.order_id=%s ORDER BY a.created_at", (value,)),
                "events": fetch_all(db,
                "SELECT e.* FROM after_sales_events e JOIN after_sales_requests a ON a.request_id=e.request_id "
                "JOIN order_items i ON i.item_id=a.item_id WHERE i.order_id=%s ORDER BY e.occurred_at,e.event_id", (value,))}
        if action == "get_repair_status":
            return {"order_id": value, "repairs": fetch_all(db,
                "SELECT r.*,a.item_id,i.name AS product_name FROM repairs r "
                "JOIN after_sales_requests a ON a.request_id=r.request_id "
                "JOIN order_items i ON i.item_id=a.item_id WHERE i.order_id=%s ORDER BY r.updated_at", (value,))}
        raise ValueError("不支持的查询")
