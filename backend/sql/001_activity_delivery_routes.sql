-- 一次性迁移。执行前备份；MySQL DDL 会隐式提交。
-- 距离为业务建模使用的近似公里数，费率为项目内统一规则。
SET NAMES utf8mb4;
SET time_zone = '+00:00';

-- 原停用活动改为已结束，避免删除开关后重新生效。
UPDATE promotions
SET ends_at = LEAST(ends_at, UTC_TIMESTAMP(6)),
    starts_at = LEAST(starts_at, UTC_TIMESTAMP(6) - INTERVAL 1 DAY),
    name = REPLACE(name, '已停用的', '历史活动：')
WHERE enabled = 0;
ALTER TABLE promotions DROP COLUMN enabled,
    ADD INDEX idx_promotion_window (starts_at, ends_at);

INSERT INTO promotions
    (promotion_id, name, sku, min_spend_cents, discount_cents, starts_at, ends_at)
VALUES
('ACT-STORE-300', '全场满300减35', NULL, 30000, 3500, '2026-11-01', '2027-01-01'),
('ACT-STORE-500', '全场满500减60', NULL, 50000, 6000, '2026-11-01', '2027-01-01'),
('ACT-STORE-1000', '全场满1000减120', NULL, 100000, 12000, '2026-11-01', '2027-01-01'),
('ACT-EARBUDS', '蓝牙耳机满199减20', 'SKU-EARBUDS', 19900, 2000, '2026-11-01', '2026-12-01'),
('ACT-KEYBOARD', '键盘满249减25', 'SKU-KEYBOARD', 24900, 2500, '2026-11-01', '2026-12-01'),
('ACT-MONITOR', '显示器满1299减150', 'SKU-MONITOR', 129900, 15000, '2026-11-01', '2026-12-01'),
('ACT-KETTLE', '电热水壶满129减15', 'SKU-KETTLE', 12900, 1500, '2026-11-01', '2026-12-01'),
('ACT-BACKPACK', '背包满159减20', 'SKU-BACKPACK', 15900, 2000, '2026-11-01', '2026-12-01'),
('ACT-SPEAKER', '音箱满159减15', 'SKU-SPEAKER', 15900, 1500, '2026-11-01', '2026-12-01'),
('ACT-DECEMBER', '十二月全场满199减20', NULL, 19900, 2000, '2026-12-01', '2027-01-01');

-- 活动有效期统一使用左闭右开区间。
CREATE VIEW current_promotions AS
SELECT promotion_id, name, sku, min_spend_cents, discount_cents, starts_at, ends_at
FROM promotions
WHERE starts_at <= UTC_TIMESTAMP(6) AND UTC_TIMESTAMP(6) < ends_at;

ALTER TABLE delivery_rules
    ADD COLUMN delivery_rule_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT UNIQUE FIRST,
    ADD COLUMN origin_region_code VARCHAR(16) NOT NULL DEFAULT '310100' COMMENT '发货城市代码',
    ADD COLUMN origin_city VARCHAR(64) NOT NULL DEFAULT '上海' COMMENT '发货城市',
    ADD COLUMN distance_km INT UNSIGNED NOT NULL DEFAULT 0 COMMENT '路线近似距离，公里',
    ADD COLUMN estimated_delivery_days SMALLINT UNSIGNED NOT NULL DEFAULT 1 COMMENT '发货后的预计运输天数';

ALTER TABLE orders
    ADD COLUMN delivery_rule_id BIGINT UNSIGNED NULL COMMENT '下单选定的配送路线',
    ADD COLUMN ship_from_city VARCHAR(64) NOT NULL DEFAULT '上海' COMMENT '下单时发货城市快照',
    ADD COLUMN promotion_name VARCHAR(128) NULL COMMENT '下单使用的活动名称快照';
UPDATE orders o JOIN delivery_rules d ON d.region_code = o.receiver_region_code
SET o.delivery_rule_id = d.delivery_rule_id;
UPDATE orders o JOIN promotions p ON p.promotion_id = o.promotion_id
SET o.promotion_name = p.name;

ALTER TABLE orders
    DROP FOREIGN KEY fk_order_region,
    DROP INDEX fk_order_region,
    DROP COLUMN receiver_region_code,
    MODIFY COLUMN delivery_rule_id BIGINT UNSIGNED NOT NULL COMMENT '下单选定的配送路线',
    ADD CONSTRAINT fk_order_delivery_rule FOREIGN KEY (delivery_rule_id)
        REFERENCES delivery_rules (delivery_rule_id);

ALTER TABLE delivery_rules
    DROP PRIMARY KEY,
    ADD PRIMARY KEY (delivery_rule_id),
    DROP INDEX delivery_rule_id,
    RENAME COLUMN region_code TO destination_region_code,
    RENAME COLUMN region_name TO destination_city,
    ADD UNIQUE KEY uk_delivery_route (origin_region_code, destination_region_code);

UPDATE delivery_rules
SET distance_km = CASE destination_region_code
    WHEN '310100' THEN 0 WHEN '330100' THEN 180 WHEN '110100' THEN 1200
    WHEN '440100' THEN 1450 WHEN '510100' THEN 2000 WHEN '650100' THEN 3900 END,
    can_deliver = 1, estimated_ship_hours = 24;
UPDATE delivery_rules
SET shipping_cents = 500 + GREATEST(CEIL(distance_km / 500.0) - 1, 0) * 300,
    estimated_delivery_days = GREATEST(1, CEIL(distance_km / 800.0));

INSERT INTO delivery_rules
    (origin_region_code, origin_city, destination_region_code, destination_city,
     distance_km, can_deliver, shipping_cents, estimated_ship_hours, estimated_delivery_days)
VALUES
('110100', '北京', '110100', '北京', 0, 1, 500, 24, 1),
('110100', '北京', '310100', '上海', 1200, 1, 1100, 24, 2),
('110100', '北京', '330100', '杭州', 1300, 1, 1100, 24, 2),
('110100', '北京', '440100', '广州', 2100, 1, 1700, 24, 3),
('110100', '北京', '510100', '成都', 1800, 1, 1400, 24, 3),
('110100', '北京', '650100', '乌鲁木齐', 2800, 1, 2000, 24, 4);

ALTER TABLE delivery_rules
    ALTER COLUMN origin_region_code DROP DEFAULT,
    ALTER COLUMN origin_city DROP DEFAULT,
    ADD CONSTRAINT ck_delivery_available CHECK (can_deliver IN (0, 1)),
    ADD CONSTRAINT ck_delivery_duration CHECK (can_deliver = 0 OR estimated_delivery_days > 0);
ALTER TABLE orders
    ALTER COLUMN ship_from_city DROP DEFAULT;

-- 业务称谓与原有主键相互独立，保留既有用户和订单编号。
UPDATE users SET display_name = REPLACE(display_name, '演示', '');
UPDATE chat_sessions SET title = REPLACE(title, '演示', '');
UPDATE chat_messages SET content = REPLACE(content, '演示', '');
