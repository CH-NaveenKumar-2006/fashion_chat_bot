// chatbot/static/script.js
function initializeChatApp() {
    const domCache = {
        chatMessages: document.getElementById('chat-messages'),
        userInput: document.getElementById('user-input'),
        sendButton: document.getElementById('send-button'),
        imageDisplayArea: document.getElementById('image-display-area'),
        clearChatButton: document.getElementById('clear-chat-button'),
        chatForm: document.getElementById('chat-form')
    };

    const requiredElements = ['chatMessages', 'userInput', 'sendButton', 'imageDisplayArea'];
    for (const id of requiredElements) {
        if (!domCache[id]) {
            console.error(`Required DOM element with ID '${id}' is missing. Aborting initialization.`);
            return;
        }
    }

    const config = {
        apiEndpoint: '/api/chat',
        maxMessageLength: 500,
        maxMessagesInDOM: 100,
        requestTimeoutMs: 45000,
        thinkingMessageId: 'thinking-indicator',
        throttleSendDelay: 500,
        maxConcurrentRequests: 2,
        retryAttempts: 2,
        requestRetryDelay: 1500,
        queueSizeLimit: 5
    };

    const state = {
        isProcessing: false,
        requestQueue: [],
        pendingRequests: new Map(),
        messageCount: 0,
        queueMessageElement: null
    };

    function throttle(func, delay) {
        let timeoutId = null;
        let lastArgs = null;
        let lastThis = null;
        let lastExecutionTime = 0;

        function invokeFunc() {
            lastExecutionTime = Date.now();
            func.apply(lastThis, lastArgs);
            timeoutId = null;
            lastArgs = null;
            lastThis = null;
        }

        return function(...args) {
            lastArgs = args;
            lastThis = this;
            const remaining = delay - (Date.now() - lastExecutionTime);
            if (timeoutId) clearTimeout(timeoutId);
            if (remaining <= 0 || remaining > delay) {
                invokeFunc();
            } else {
                timeoutId = setTimeout(invokeFunc, remaining);
            }
        };
    }

    function debounce(func, delay) {
        let timeoutId;
        return (...args) => {
            clearTimeout(timeoutId);
            timeoutId = setTimeout(() => func(...args), delay);
        };
    }

    const debouncedScrollToBottom = debounce(() => {
        domCache.chatMessages.scrollTop = domCache.chatMessages.scrollHeight;
    }, 5);

    function appendMessage(sender, content, isHtml = false, messageId = null) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}-message`;
        if (messageId) messageDiv.id = messageId;
        messageDiv.setAttribute('role', 'status');

        const p = document.createElement('p');
        if (isHtml) {
            p.innerHTML = content;
        } else {
            p.textContent = content;
        }

        messageDiv.appendChild(p);
        domCache.chatMessages.appendChild(messageDiv);
        state.messageCount++;

        while (state.messageCount > config.maxMessagesInDOM && domCache.chatMessages.firstElementChild) {
            domCache.chatMessages.removeChild(domCache.chatMessages.firstElementChild);
            state.messageCount--;
        }

        debouncedScrollToBottom();
        return messageDiv;
    }

    async function displayGeneratedImage(imageUrl) {
        domCache.imageDisplayArea.innerHTML = '';
        if (!imageUrl || imageUrl.trim() === '') return;

        try {
            new URL(imageUrl);
        } catch {
            appendMessage('bot', 'Error: Received an invalid image URL from the server.');
            return;
        }

        const imgElement = document.createElement('img');
        imgElement.src = imageUrl;
        imgElement.alt = "Generated fashion item";
        imgElement.className = 'generated-image loading';
        imgElement.loading = 'lazy';
        imgElement.style.opacity = '0';

        try {
            const imgPromise = new Promise((resolve, reject) => {
                imgElement.onload = resolve;
                imgElement.onerror = reject;
                domCache.imageDisplayArea.appendChild(imgElement);
            });
            await imgPromise;
            if (imgElement.decode) await imgElement.decode();
            imgElement.classList.remove('loading');
            imgElement.style.opacity = '1';
            debouncedScrollToBottom();
        } catch (error) {
            imgElement.alt = "Image failed to load";
            imgElement.classList.remove('loading');
            imgElement.classList.add('error');
            imgElement.style.opacity = '1';
            appendMessage('bot', 'Error: Failed to load generated image.');
        }
    }

    function showThinkingIndicator() {
        if (!document.getElementById(config.thinkingMessageId)) {
            appendMessage('bot', 'Fashion Bot is crafting your style... Just a moment! ⏳', false, config.thinkingMessageId);
        }
    }

    function hideThinkingIndicator() {
        const indicator = document.getElementById(config.thinkingMessageId);
        if (indicator && domCache.chatMessages.contains(indicator)) {
            domCache.chatMessages.removeChild(indicator);
        }
    }

    function resetInput() {
        domCache.userInput.value = '';
        domCache.userInput.focus();
    }

    function disableUI() {
        domCache.sendButton.disabled = true;
        domCache.userInput.disabled = true;
        domCache.userInput.placeholder = "Please wait, Fashion Bot is busy...";
        if (domCache.clearChatButton) domCache.clearChatButton.disabled = true;
    }

    function enableUI() {
        domCache.userInput.disabled = false;
        domCache.sendButton.disabled = false;
        domCache.userInput.placeholder = "Describe your dream outfit (e.g., 'red party dress for Diwali')...";
        if (domCache.clearChatButton) domCache.clearChatButton.disabled = false;
        domCache.userInput.focus();
    }

    async function sendRequestWithRetries(message, controller, attempt = 0) {
        let timeoutId = null;
        try {
            timeoutId = setTimeout(() => controller.abort('Request timed out'), config.requestTimeoutMs);

            const response = await fetch(config.apiEndpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message }),
                signal: controller.signal
            });

            clearTimeout(timeoutId);

            if (controller.signal.aborted) throw new DOMException('Request aborted', 'AbortError');
            if (!response.ok) {
                const errorText = await response.text();
                throw new Error(`HTTP error: ${response.status} - ${errorText}`);
            }

            const data = await response.json();
            hideThinkingIndicator();
            await displayGeneratedImage(data.image_url);
            appendMessage('bot', data.text_response);
            if (data.comparison_table) appendMessage('bot', data.comparison_table, true);
            return true;
        } catch (error) {
            clearTimeout(timeoutId);
            if (error.name === 'AbortError') {
                if (error.message === 'Request timed out' && attempt < config.retryAttempts) {
                    hideThinkingIndicator();
                    appendMessage('bot', `Oops, that took too long. Retrying...`);
                    showThinkingIndicator();
                    await new Promise(resolve => setTimeout(resolve, config.requestRetryDelay));
                    return await sendRequestWithRetries(message, controller, attempt + 1);
                }
                return false;
            }
            if (attempt < config.retryAttempts) {
                hideThinkingIndicator();
                appendMessage('bot', `An unexpected error occurred. Retrying...`);
                showThinkingIndicator();
                await new Promise(resolve => setTimeout(resolve, config.requestRetryDelay));
                return await sendRequestWithRetries(message, controller, attempt + 1);
            } else {
                hideThinkingIndicator();
                appendMessage('bot', `Final attempt failed. Please try again later.`);
                return false;
            }
        } finally {
            state.pendingRequests.delete(controller);
        }
    }

    async function processQueue() {
        if (state.requestQueue.length === 0 && state.queueMessageElement) {
            if (domCache.chatMessages.contains(state.queueMessageElement)) {
                domCache.chatMessages.removeChild(state.queueMessageElement);
            }
            state.queueMessageElement = null;
        }

        while (state.requestQueue.length > 0 && state.pendingRequests.size < config.maxConcurrentRequests) {
            const nextMessage = state.requestQueue.shift();
            const controller = new AbortController();
            state.pendingRequests.set(controller, nextMessage);
            showThinkingIndicator();
            await sendRequestWithRetries(nextMessage, controller);
            hideThinkingIndicator();
            if (state.pendingRequests.size === 0 && state.requestQueue.length === 0) {
                enableUI();
            } else {
                disableUI();
            }
        }

        if (state.requestQueue.length > 0 && !state.queueMessageElement) {
            state.queueMessageElement = appendMessage('bot', `I'm processing your previous requests. (${state.requestQueue.length} pending)`, false, 'queue-indicator');
        } else if (state.requestQueue.length > 0 && state.queueMessageElement) {
            state.queueMessageElement.querySelector('p').textContent = `I'm processing your previous requests. (${state.requestQueue.length} pending)`;
        }
    }

    function handleUserMessage(message) {
        appendMessage('user', message);
        resetInput();

        if (state.pendingRequests.size >= config.maxConcurrentRequests || state.requestQueue.length > 0) {
            if (state.requestQueue.length >= config.queueSizeLimit) {
                appendMessage('bot', `My queue is full. Please wait a moment.`);
                return;
            }
            state.requestQueue.push(message);
            appendMessage('bot', `Your request has been added to the queue! (${state.requestQueue.length} pending)`);
            disableUI();
            processQueue();
            return;
        }

        disableUI();
        const controller = new AbortController();
        state.pendingRequests.set(controller, message);
        showThinkingIndicator();
        sendRequestWithRetries(message, controller).finally(() => processQueue());
    }

    function clearChat() {
        state.pendingRequests.forEach(controller => controller.abort('Chat cleared by user.'));
        state.pendingRequests.clear();
        state.requestQueue.length = 0;
        state.messageCount = 0;
        domCache.chatMessages.innerHTML = `<article class="message bot-message" role="status"><p>Hello! I'm your AI Fashion Assistant. Tell me what kind of outfit you're looking for!</p></article>`;
        domCache.imageDisplayArea.innerHTML = '';
        state.queueMessageElement = null;
        hideThinkingIndicator();
        enableUI();
        appendMessage('bot', 'Chat history cleared. How can I assist you next?', false);
    }

    const throttledSend = throttle(() => {
        const message = domCache.userInput.value.trim();
        if (!message) {
            domCache.userInput.classList.add('input-error');
            setTimeout(() => domCache.userInput.classList.remove('input-error'), 1000);
            return;
        }
        if (message.length > config.maxMessageLength) {
            appendMessage('bot', `Please keep your message under ${config.maxMessageLength} characters.`);
            return;
        }
        handleUserMessage(message);
    }, config.throttleSendDelay);

    function handleSendMessage(event) {
        event.preventDefault();
        throttledSend();
    }

    function handleKeyPress(event) {
        if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
            handleSendMessage(event);
        }
    }

    window.addEventListener('beforeunload', () => {
        state.pendingRequests.forEach(controller => controller.abort('User navigated away.'));
        state.pendingRequests.clear();
        state.requestQueue.length = 0;
    });

    if (domCache.chatForm) domCache.chatForm.addEventListener('submit', handleSendMessage);
    domCache.sendButton.addEventListener('click', handleSendMessage);
    domCache.userInput.addEventListener('keypress', handleKeyPress);
    if (domCache.clearChatButton) domCache.clearChatButton.addEventListener('click', clearChat);
    domCache.userInput.focus();
    console.log('Chat application initialized.');
}

document.addEventListener('DOMContentLoaded', initializeChatApp);