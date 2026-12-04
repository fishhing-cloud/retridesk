const { createApp } = Vue;

createApp({
    data() {
        return {
            messages: [],
            userInput: '',
            isLoading: false,
            activeNav: 'newChat',
            API_URL: '/chat',
            abortController: null,
            // 当前单用户版本直接使用已导入订单的用户。
            userId: 'u_customer',
            sessionId: 'session_' + Date.now(),
            sessions: [],
            showHistorySidebar: false,
            isComposing: false,
            // 文档管理相关
            documents: [],
            documentsLoading: false,
            selectedFiles: [],
            isUploading: false,
            uploadProgress: ''
        };
    },
    mounted() {
        this.configureMarked();
    },
    methods: {
        configureMarked() {
            marked.setOptions({
                highlight: function(code, lang) {
                    const language = hljs.getLanguage(lang) ? lang : 'plaintext';
                    return hljs.highlight(code, { language }).value;
                },
                langPrefix: 'hljs language-',
                breaks: true,
                gfm: true
            });
        },
        
        parseMarkdown(text) {
            if (!window.DOMPurify) return this.escapeHtml(text);
            return DOMPurify.sanitize(marked.parse(text));
        },

        operationStatus(status) {
            return ({ pending_confirmation: '待确认', succeeded: '已执行', cancelled: '已取消',
                expired: '已过期，请重新申请', invalidated: '状态已变化，请重新申请',
                unpaid: '未付款', paid: '已付款', shipped: '已发货', delivered: '已签收' })[status] || status;
        },

        async refreshOperations(sessionId) {
            const response = await fetch(`/operations?session_id=${encodeURIComponent(sessionId)}`);
            if (!response.ok) throw new Error('无法读取操作状态，请稍后重试');
            const data = await response.json();
            const latest = new Map(data.operations.map(operation => [operation.operation_id, operation]));
            for (const message of this.messages) {
                if (message.sessionId !== sessionId) continue;
                for (const operation of message.operations || []) {
                    const fresh = latest.get(operation.operation_id);
                    if (fresh) Object.assign(operation, fresh);
                    if (operation.status !== 'pending_confirmation') operation.error = '';
                }
            }
        },

        async decideOperation(message, operation, confirm) {
            if (operation.busy || operation.status !== 'pending_confirmation') return;
            operation.busy = true;
            operation.error = '';
            try {
                const response = await fetch(`/operations/${encodeURIComponent(operation.operation_id)}/${confirm ? 'confirm' : 'cancel'}`, {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ session_id: message.sessionId })
                });
                const data = await response.json();
                if (!response.ok) throw new Error(data.detail || '操作暂时失败');
                Object.assign(operation, data);
                await this.refreshOperations(message.sessionId);
            } catch (error) {
                operation.error = error.message;
                // A network error may happen after commit; reload before another click.
                try { await this.refreshOperations(message.sessionId); } catch (_) { /* Keep retry available. */ }
            } finally {
                operation.busy = false;
            }
        },
        
        escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        },

        formatCandidateKLabel(trace) {
            if (!trace || trace.candidate_k == null) {
                return '';
            }
            const k = trace.candidate_k;
            if (trace.candidate_k_config_error) {
                return `Milvus 候选池：${k}（${trace.candidate_k_config_error}，已回退倍数计算）`;
            }
            if (trace.candidate_k_source === 'env') {
                return `Milvus 候选池：${k}（环境变量 RETRIEVAL_CANDIDATE_K）`;
            }
            const multiplier = trace.retrieval_candidate_multiplier;
            if (multiplier != null) {
                return `Milvus 候选池：${k}（top_k × ${multiplier}）`;
            }
            return `Milvus 候选池：${k}`;
        },

        hasRetrievalFunnel(trace) {
            if (!trace) {
                return false;
            }
            return trace.recall_count != null
                || trace.post_merge_candidate_count != null
                || trace.candidate_count != null;
        },

        handleCompositionStart() {
            this.isComposing = true;
        },
        
        handleCompositionEnd() {
            this.isComposing = false;
        },
        
        handleKeyDown(event) {
            // 如果是回车键且不是Shift+回车，且不在输入法组合中
            if (event.key === 'Enter' && !event.shiftKey && !this.isComposing) {
                event.preventDefault();
                this.handleSend();
            }
        },
        
        handleStop() {
            if (this.abortController) {
                this.abortController.abort();
            }
        },
        
        async handleSend() {
            const text = this.userInput.trim();
            if (!text || this.isLoading || this.isComposing) return;

            // Add user message
            this.messages.push({
                text: text,
                isUser: true
            });
            
            this.userInput = '';
            this.$nextTick(() => {
                this.resetTextareaHeight();
                this.scrollToBottom();
            });

            // Show loading
            this.isLoading = true;

            // 立刻创建气泡，显示思考动画（二合一：思考 + 流式输出在同一个气泡）
            this.messages.push({ 
                text: '', 
                isUser: false, 
                isThinking: true, 
                ragTrace: null,
                ragSteps: [],
                operations: [],
                sessionId: this.sessionId
            });
            const botMsgIdx = this.messages.length - 1;
            const botMessage = this.messages[botMsgIdx];
            const requestSessionId = this.sessionId;

            // 用于终止请求
            this.abortController = new AbortController();

            try {
                const response = await fetch('/chat/stream', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ 
                        message: text,
                        user_id: this.userId,
                        session_id: requestSessionId
                    }),
                    signal: this.abortController.signal,
                });

                if (!response.ok) throw new Error(`HTTP ${response.status}`);

                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                
                let buffer = '';
                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    
                    buffer += decoder.decode(value, { stream: true });
                    
                    let eventEndIndex;
                    while ((eventEndIndex = buffer.indexOf('\n\n')) !== -1) {
                        const eventStr = buffer.slice(0, eventEndIndex);
                        buffer = buffer.slice(eventEndIndex + 2);
                        
                        if (eventStr.startsWith('data: ')) {
                            const dataStr = eventStr.slice(6);
                            if (dataStr === '[DONE]') continue;
                            try {
                                const data = JSON.parse(dataStr);
                                if (data.type === 'content') {
                                    // 收到第一个 token 时关闭思考动画
                                    if (botMessage.isThinking) {
                                        botMessage.isThinking = false;
                                    }
                                    botMessage.text += data.content;
                                } else if (data.type === 'trace') {
                                    botMessage.ragTrace = data.rag_trace;
                                    botMessage.operations = data.rag_trace.operations || [];
                                    if (botMessage.operations.length) {
                                        this.refreshOperations(requestSessionId).catch(() => {});
                                    }
                                } else if (data.type === 'rag_step') {
                                    // 实时 RAG 检索步骤 — 直接显示在思考气泡内
                                    if (!botMessage.ragSteps) {
                                        botMessage.ragSteps = [];
                                    }
                                    botMessage.ragSteps.push(data.step);
                                } else if (data.type === 'error') {
                                    botMessage.isThinking = false;
                                    botMessage.text += `\n[Error: ${data.content}]`;
                                }
                            } catch (e) {
                                console.warn('SSE parse error:', e);
                            }
                        }
                    }
                    this.$nextTick(() => this.scrollToBottom());
                }

            } catch (error) {
                if (error.name === 'AbortError') {
                    // 用户主动终止
                    botMessage.isThinking = false;
                    if (!botMessage.text) {
                        botMessage.text = '(已终止回答)';
                    } else {
                        botMessage.text += '\n\n_(回答已被终止)_';
                    }
                } else {
                    console.error('Error:', error);
                    botMessage.isThinking = false;
                    botMessage.text = `喵呜... 出了点问题：${error.message}`;
                }
            } finally {
                this.isLoading = false;
                this.abortController = null;
                this.$nextTick(() => this.scrollToBottom());
            }
        },
        
        autoResize(event) {
            const textarea = event.target;
            textarea.style.height = 'auto';
            textarea.style.height = textarea.scrollHeight + 'px';
        },
        
        resetTextareaHeight() {
            if (this.$refs.textarea) {
                this.$refs.textarea.style.height = 'auto';
            }
        },
        
        scrollToBottom() {
            if (this.$refs.chatContainer) {
                this.$refs.chatContainer.scrollTop = this.$refs.chatContainer.scrollHeight;
            }
        },
        
        handleNewChat() {
            this.messages = [];
            this.sessionId = 'session_' + Date.now();
            this.activeNav = 'newChat';
            this.showHistorySidebar = false;
        },
        
        handleClearChat() {
            if (confirm('确定要清空当前对话吗？喵？')) {
                this.messages = [];
            }
        },
        
        async handleHistory() {
            this.activeNav = 'history';
            this.showHistorySidebar = true;
            try {
                const response = await fetch(`/sessions/${this.userId}`);
                if (!response.ok) {
                    throw new Error('Failed to load sessions');
                }
                const data = await response.json();
                this.sessions = data.sessions;
            } catch (error) {
                console.error('Error loading sessions:', error);
                alert('加载历史记录失败：' + error.message);
            }
        },
        
        async loadSession(sessionId) {
            this.sessionId = sessionId;
            this.showHistorySidebar = false;
            this.activeNav = 'newChat';
            
            // 从后端加载历史消息
            try {
                const response = await fetch(`/sessions/${this.userId}/${sessionId}`);
                if (!response.ok) {
                    throw new Error('Failed to load session messages');
                }
                const data = await response.json();
                
                // 转换消息格式并显示
                this.messages = data.messages.map(msg => ({
                    text: msg.content,
                    isUser: msg.type === 'human',
                    ragTrace: msg.rag_trace || null,
                    operations: msg.rag_trace?.operations || [],
                    sessionId
                }));
                if (this.messages.some(message => message.operations.length)) {
                    await this.refreshOperations(sessionId);
                }
                
                this.$nextTick(() => {
                    this.scrollToBottom();
                });
            } catch (error) {
                console.error('Error loading session:', error);
                alert('加载会话失败：' + error.message);
                this.messages = [];
            }
        },

        async deleteSession(sessionId) {
            if (!confirm(`确定要删除会话 "${sessionId}" 吗？`)) {
                return;
            }

            try {
                const response = await fetch(`/sessions/${this.userId}/${sessionId}`, {
                    method: 'DELETE'
                });

                const payload = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(payload.detail || 'Delete failed');
                }

                this.sessions = this.sessions.filter(s => s.session_id !== sessionId);

                if (this.sessionId === sessionId) {
                    this.messages = [];
                    this.sessionId = 'session_' + Date.now();
                    this.activeNav = 'newChat';
                }

                if (payload.message) {
                    alert(payload.message);
                }
            } catch (error) {
                console.error('Error deleting session:', error);
                alert('删除会话失败：' + error.message);
            }
        },
        
        handleSettings() {
            this.activeNav = 'settings';
            this.showHistorySidebar = false;
            // 加载文档列表
            this.loadDocuments();
        },
        
        async loadDocuments() {
            this.documentsLoading = true;
            try {
                const response = await fetch('/documents');
                if (!response.ok) {
                    throw new Error('Failed to load documents');
                }
                const data = await response.json();
                this.documents = data.documents;
            } catch (error) {
                console.error('Error loading documents:', error);
                alert('加载文档列表失败：' + error.message);
            } finally {
                this.documentsLoading = false;
            }
        },
        
        handleFileSelect(event) {
            this.selectedFiles = Array.from(event.target.files || []);
            this.uploadProgress = '';
        },

        async uploadDocument() {
            if (this.isUploading || !this.selectedFiles.length) {
                return;
            }

            this.isUploading = true;
            const files = this.selectedFiles;
            const failed = [];
            try {
                for (const [index, file] of files.entries()) {
                    this.uploadProgress = `正在上传 ${index + 1}/${files.length}：${file.name}`;
                    try {
                        const formData = new FormData();
                        formData.append('file', file);
                        const response = await fetch('/documents/upload', {
                            method: 'POST',
                            body: formData
                        });
                        if (!response.ok) {
                            const error = await response.json().catch(() => ({}));
                            throw new Error(error.detail || `HTTP ${response.status}`);
                        }
                    } catch (error) {
                        failed.push({ file, message: error.message });
                    }
                }

                this.selectedFiles = failed.map(({ file }) => file);
                if (this.$refs.fileInput) {
                    this.$refs.fileInput.value = '';
                }
                const summary = `上传成功 ${files.length - failed.length}/${files.length}`;
                this.uploadProgress = failed.length
                    ? summary + '。失败文件：' + failed.map(({ file, message }) => `${file.name}（${message}）`).join('；')
                    : summary;
                await this.loadDocuments();
            } finally {
                this.isUploading = false;
            }
        },

        async deleteDocument(filename) {
            if (!confirm(`确定要删除文档 "${filename}" 吗？这将同时删除 Milvus 中的所有相关向量。`)) {
                return;
            }
            
            try {
                const response = await fetch(`/documents/${encodeURIComponent(filename)}`, {
                    method: 'DELETE'
                });
                
                if (!response.ok) {
                    const error = await response.json();
                    throw new Error(error.detail || 'Delete failed');
                }
                
                const data = await response.json();
                alert(data.message);
                
                // 刷新文档列表
                await this.loadDocuments();
                
            } catch (error) {
                console.error('Error deleting document:', error);
                alert('删除文档失败：' + error.message);
            }
        },
        
        getFileIcon(fileType) {
            if (fileType === 'PDF') {
                return 'fas fa-file-pdf';
            } else if (fileType === 'Word') {
                return 'fas fa-file-word';
            } else if (fileType === 'Excel') {
                return 'fas fa-file-excel';
            }
            return 'fas fa-file';
        }
    },
    watch: {
        messages: {
            handler() {
                this.$nextTick(() => {
                    this.scrollToBottom();
                });
            },
            deep: true
        }
    }
}).mount('#app');
