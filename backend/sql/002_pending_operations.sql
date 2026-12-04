-- Confirmed tool operations. Business fixtures are not changed by this migration.
CREATE TABLE IF NOT EXISTS pending_operations (
    operation_id CHAR(32) PRIMARY KEY COMMENT '待确认操作编号',
    user_id VARCHAR(64) NOT NULL COMMENT '所属用户',
    session_id VARCHAR(96) NOT NULL COMMENT '所属会话',
    action VARCHAR(32) NOT NULL COMMENT '后端支持的业务动作',
    parameters JSON NOT NULL COMMENT '准备阶段确定的参数',
    preview JSON NOT NULL COMMENT '展示给用户的操作预览',
    snapshot JSON NOT NULL COMMENT '生成预览时的业务状态',
    signature CHAR(64) NOT NULL COMMENT '同会话相同预览的去重标记',
    status VARCHAR(24) NOT NULL COMMENT 'pending_confirmation/succeeded/cancelled/expired/invalidated',
    result JSON NULL COMMENT '已执行结果或失效原因',
    created_at DATETIME(6) NOT NULL,
    expires_at DATETIME(6) NOT NULL,
    executed_at DATETIME(6) NULL,
    INDEX idx_operation_session (user_id,session_id,created_at),
    INDEX idx_operation_signature (user_id,session_id,signature,status),
    CONSTRAINT fk_operation_user FOREIGN KEY (user_id) REFERENCES users(user_id),
    CONSTRAINT ck_operation_status CHECK (status IN ('pending_confirmation','succeeded','cancelled','expired','invalidated'))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
COMMENT='用户确认前的操作草稿与确认后的执行结果';
