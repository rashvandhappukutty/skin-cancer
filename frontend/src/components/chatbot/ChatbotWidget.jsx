import { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import {
  MessageSquare,
  X,
  Send,
  User,
  Bot,
  Activity,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  AlertTriangle,
  Copy,
  Check,
  Trash2,
  Maximize2,
  Minimize2,
} from 'lucide-react';

const STORAGE_KEY = 'skinfuse_chatbot_history_v1';

const formatTime = (date = new Date()) =>
  date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

const createWelcomeMessage = () => ({
  type: 'bot',
  text: "Hello! I'm the **SKIN-FUSE AI Assistant**. Ask me anything — general science, programming, math, SKIN-FUSE Net architecture, or melanoma clinical guidance (grounded in curated sources when relevant).\n\n*Clinical information is for research and educational use only — not a medical diagnosis.*",
  timestamp: formatTime(),
});

const splitTableBlocks = (markdown) => {
  if (typeof markdown !== 'string' || !markdown.includes('|')) {
    return [{ kind: 'markdown', content: markdown || '' }];
  }
  const lines = markdown.split('\n');
  const blocks = [];
  let buffer = [];
  let i = 0;

  const isSeparatorLine = (line) =>
    /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);

  while (i < lines.length) {
    if (
      i + 1 < lines.length &&
      lines[i].includes('|') &&
      isSeparatorLine(lines[i + 1])
    ) {
      if (buffer.length) {
        blocks.push({ kind: 'markdown', content: buffer.join('\n') });
        buffer = [];
      }
      const tableLines = [lines[i], lines[i + 1]];
      i += 2;
      while (i < lines.length && lines[i].includes('|') && lines[i].trim() !== '') {
        tableLines.push(lines[i]);
        i += 1;
      }
      const parseRow = (row) =>
        row
          .trim()
          .replace(/^\|/, '')
          .replace(/\|$/, '')
          .split('|')
          .map((cell) => cell.trim());

      blocks.push({
        kind: 'table',
        headers: parseRow(tableLines[0]),
        rows: tableLines.slice(2).map(parseRow),
      });
    } else {
      buffer.push(lines[i]);
      i += 1;
    }
  }
  if (buffer.length) {
    blocks.push({ kind: 'markdown', content: buffer.join('\n') });
  }
  return blocks;
};

const MarkdownContent = ({ text }) => {
  const blocks = splitTableBlocks(text);

  return (
    <div className="space-y-2 leading-relaxed break-words">
      {blocks.map((block, idx) =>
        block.kind === 'table' ? (
          <div key={idx} className="overflow-x-auto my-2 rounded-lg border border-gray-200">
            <table className="min-w-full text-xs text-left border-collapse">
              <thead className="bg-gray-100 text-gray-800 font-semibold">
                <tr>
                  {block.headers.map((h, hIdx) => (
                    <th key={hIdx} className="px-2.5 py-1.5 border-b border-gray-200">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {block.rows.map((row, rIdx) => (
                  <tr key={rIdx} className={rIdx % 2 === 0 ? 'bg-white' : 'bg-gray-50'}>
                    {row.map((cell, cIdx) => (
                      <td key={cIdx} className="px-2.5 py-1.5 border-b border-gray-100">
                        {cell}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <ReactMarkdown
            key={idx}
            components={{
              p: ({ children }) => <p className="mb-1.5 last:mb-0">{children}</p>,
              ul: ({ children }) => <ul className="list-disc pl-4 space-y-1 my-1">{children}</ul>,
              ol: ({ children }) => <ol className="list-decimal pl-4 space-y-1 my-1">{children}</ol>,
              h1: ({ children }) => <h4 className="font-bold text-sm mt-2 mb-1">{children}</h4>,
              h2: ({ children }) => <h4 className="font-bold text-sm mt-2 mb-1">{children}</h4>,
              h3: ({ children }) => <h5 className="font-semibold text-xs uppercase tracking-wide mt-2 mb-1">{children}</h5>,
              pre: ({ children }) => (
                <pre className="bg-slate-900 text-slate-100 rounded-lg p-2.5 overflow-x-auto text-xs font-mono my-1.5">
                  {children}
                </pre>
              ),
              code: ({ className, children, ...props }) => {
                const isBlock = Boolean(className) || String(children).includes('\n');
                if (isBlock) {
                  return (
                    <code className={`font-mono text-xs ${className || ''}`} {...props}>
                      {children}
                    </code>
                  );
                }
                return (
                  <code className="bg-gray-100 text-primary px-1 py-0.5 rounded text-xs font-mono" {...props}>
                    {children}
                  </code>
                );
              },
              a: ({ href, children }) => (
                <a
                  href={href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-accent underline hover:opacity-80"
                >
                  {children}
                </a>
              ),
            }}
          >
            {block.content}
          </ReactMarkdown>
        )
      )}
    </div>
  );
};

const ChatbotWidget = () => {
  const [isOpen, setIsOpen] = useState(false);
  const [isExpanded, setIsExpanded] = useState(false);
  const [messages, setMessages] = useState(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      // ignore storage errors
    }
    return [createWelcomeMessage()];
  });
  const [inputValue, setInputValue] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [expandedEvidence, setExpandedEvidence] = useState({});
  const [copiedIdx, setCopiedIdx] = useState(null);
  const messagesEndRef = useRef(null);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(messages.slice(-30)));
    } catch {
      // ignore storage errors
    }
  }, [messages]);

  useEffect(() => {
    if (messagesEndRef.current) {
      messagesEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, isOpen, isLoading]);

  const toggleEvidence = (idx) => {
    setExpandedEvidence((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  const handleCopy = async (text, idx) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedIdx(idx);
      setTimeout(() => setCopiedIdx((curr) => (curr === idx ? null : curr)), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleClear = () => {
    const reset = [createWelcomeMessage()];
    setMessages(reset);
    setExpandedEvidence({});
    setCopiedIdx(null);
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore storage errors
    }
  };

  const handleSend = async (e) => {
    e.preventDefault();
    if (!inputValue.trim() || isLoading) return;

    const userMsg = inputValue.trim();
    const userEntry = { type: 'user', text: userMsg, timestamp: formatTime() };
    const historyPayload = messages
      .filter((m) => !m.isError)
      .slice(-8)
      .map((m) => ({ role: m.type === 'user' ? 'user' : 'assistant', text: m.text }));

    setMessages((prev) => [...prev, userEntry]);
    setInputValue('');
    setIsLoading(true);

    try {
      const rawApiUrl = import.meta.env.VITE_API_URL || 'http://localhost:8000';
      const apiUrl = rawApiUrl.replace(/\/$/, '');
      const response = await fetch(`${apiUrl}/rag-chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: userMsg,
          history: historyPayload,
          rag_enabled: true,
        }),
      });

      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = data?.detail || `Server returned status ${response.status}`;
        throw new Error(detail);
      }

      setMessages((prev) => [
        ...prev,
        {
          type: 'bot',
          text: data.answer || 'No response generated.',
          timestamp: formatTime(),
          citedIds: data.valid_citations || [],
          invalidCitations: data.invalid_citations || [],
          abstained: Boolean(data.abstained),
          passages: data.passages || [],
          warnings: data.warnings || [],
          safetyFlags: data.safety_flags || [],
        },
      ]);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          type: 'bot',
          isError: true,
          timestamp: formatTime(),
          text: `Assistant unavailable: ${error.message}. Ensure the FastAPI backend and local Ollama (llama3.2) service are running.`,
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <>
      {/* Floating Button */}
      <button
        onClick={() => setIsOpen(true)}
        aria-label="Open SKIN-FUSE AI Assistant"
        className={`fixed bottom-6 right-6 w-14 h-14 bg-primary text-white rounded-full flex items-center justify-center shadow-2xl hover:scale-110 transition-transform z-50 ${isOpen ? 'hidden' : 'block'}`}
      >
        <MessageSquare size={24} />
      </button>

      {/* Chat Panel */}
      {isOpen && (
        <div
          className={`fixed bottom-6 right-6 bg-white rounded-2xl shadow-2xl z-50 flex flex-col border border-gray-200 overflow-hidden animate-fade-in-up transition-all ${
            isExpanded ? 'w-[92vw] md:w-[540px]' : 'w-80 md:w-96'
          }`}
          style={{ height: isExpanded ? '640px' : '520px' }}
        >
          {/* Header */}
          <div className="bg-primary text-white p-4 flex justify-between items-center shrink-0">
            <div className="flex items-center">
              <Activity className="text-accent mr-2" size={20} />
              <div>
                <h3 className="font-bold text-sm">SKIN-FUSE Assistant</h3>
                <p className="text-xs text-accent">General AI &amp; Clinical RAG</p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleClear}
                title="Clear conversation"
                aria-label="Clear conversation"
                className="text-gray-300 hover:text-white transition-colors p-1"
              >
                <Trash2 size={16} />
              </button>
              <button
                type="button"
                onClick={() => setIsExpanded((v) => !v)}
                title={isExpanded ? 'Compact view' : 'Expand view'}
                aria-label={isExpanded ? 'Compact view' : 'Expand view'}
                className="text-gray-300 hover:text-white transition-colors p-1"
              >
                {isExpanded ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
              </button>
              <button
                type="button"
                onClick={() => setIsOpen(false)}
                aria-label="Close assistant"
                className="text-gray-300 hover:text-white transition-colors p-1"
              >
                <X size={20} />
              </button>
            </div>
          </div>

          {/* Messages Area */}
          <div className="flex-1 overflow-y-auto p-4 bg-gray-50 space-y-4">
            {messages.map((msg, idx) => (
              <div key={idx} className={`flex ${msg.type === 'user' ? 'justify-end' : 'justify-start'}`}>
                <div className={`flex max-w-[90%] ${msg.type === 'user' ? 'flex-row-reverse' : 'flex-row'}`}>
                  <div
                    className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 ${
                      msg.type === 'user' ? 'bg-accent ml-2' : 'bg-primary mr-2'
                    }`}
                  >
                    {msg.type === 'user' ? (
                      <User size={14} className="text-white" />
                    ) : (
                      <Bot size={14} className="text-white" />
                    )}
                  </div>
                  <div className="flex flex-col min-w-0">
                    <div
                      className={`p-3 rounded-2xl text-sm shadow-sm ${
                        msg.type === 'user'
                          ? 'bg-accent text-white rounded-tr-none'
                          : msg.isError
                            ? 'bg-red-50 text-red-800 border border-red-200 rounded-tl-none'
                            : 'bg-white text-gray-800 border border-gray-100 rounded-tl-none'
                      }`}
                    >
                      {msg.type === 'user' ? (
                        <p className="whitespace-pre-wrap leading-relaxed">{msg.text}</p>
                      ) : (
                        <MarkdownContent text={msg.text} />
                      )}

                      {msg.citedIds && msg.citedIds.length > 0 && (
                        <div className="mt-2 pt-2 border-t border-gray-100 flex flex-wrap gap-1">
                          {msg.citedIds.map((cid) => (
                            <span
                              key={cid}
                              className="inline-block px-2 py-0.5 text-[10px] font-mono font-semibold bg-blue-50 text-primary rounded border border-blue-200"
                            >
                              [{cid}]
                            </span>
                          ))}
                        </div>
                      )}

                      {msg.invalidCitations && msg.invalidCitations.length > 0 && (
                        <div className="mt-2 flex items-center text-[11px] text-amber-700 bg-amber-50 px-2 py-1 rounded border border-amber-200">
                          <AlertTriangle size={12} className="mr-1 shrink-0" />
                          Unverified citations: {msg.invalidCitations.join(', ')}
                        </div>
                      )}

                      {msg.passages && msg.passages.length > 0 && (
                        <div className="mt-2 pt-2 border-t border-gray-100">
                          <button
                            type="button"
                            onClick={() => toggleEvidence(idx)}
                            className="text-xs font-semibold text-primary hover:underline flex items-center gap-1"
                          >
                            {expandedEvidence[idx] ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                            Retrieved Clinical Evidence ({msg.passages.length})
                          </button>

                          {expandedEvidence[idx] && (
                            <div className="mt-2 space-y-2 max-h-48 overflow-y-auto pr-1">
                              {msg.passages.map((p) => (
                                <div
                                  key={p.chunk_id}
                                  className="p-2 rounded-lg bg-gray-50 border border-gray-200 text-[11px] text-gray-700"
                                >
                                  <div className="flex justify-between items-center font-mono text-[10px] text-primary font-semibold mb-1">
                                    <span>{p.chunk_id}</span>
                                    <span>score: {Number(p.score).toFixed(3)}</span>
                                  </div>
                                  <div className="font-semibold text-gray-800 mb-1">
                                    {p.source_title}
                                    {p.section ? ` · ${p.section}` : ''}
                                  </div>
                                  <p className="text-gray-600 line-clamp-4">{p.text}</p>
                                  {p.url_or_path && p.url_or_path.startsWith('http') && (
                                    <a
                                      href={p.url_or_path}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      className="inline-flex items-center gap-1 text-[10px] text-accent hover:underline mt-1"
                                    >
                                      Source <ExternalLink size={10} />
                                    </a>
                                  )}
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>

                    <div
                      className={`flex items-center gap-2 mt-1 text-[10px] text-gray-400 ${
                        msg.type === 'user' ? 'justify-end pr-1' : 'justify-between pl-1'
                      }`}
                    >
                      <span>{msg.timestamp || ''}</span>
                      {msg.type === 'bot' && !msg.isError && (
                        <button
                          type="button"
                          onClick={() => handleCopy(msg.text, idx)}
                          className="inline-flex items-center gap-1 hover:text-primary transition-colors"
                          title="Copy response"
                        >
                          {copiedIdx === idx ? (
                            <>
                              <Check size={11} className="text-green-600" /> Copied
                            </>
                          ) : (
                            <>
                              <Copy size={11} /> Copy
                            </>
                          )}
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            ))}

            {isLoading && (
              <div className="flex justify-start">
                <div className="flex items-center gap-2 bg-white border border-gray-100 px-3.5 py-2.5 rounded-2xl text-xs text-gray-500 shadow-sm">
                  <span className="flex gap-1">
                    <span className="w-1.5 h-1.5 bg-primary/60 rounded-full animate-bounce" />
                    <span className="w-1.5 h-1.5 bg-primary/60 rounded-full animate-bounce [animation-delay:0.15s]" />
                    <span className="w-1.5 h-1.5 bg-primary/60 rounded-full animate-bounce [animation-delay:0.3s]" />
                  </span>
                  <span>Thinking...</span>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Input Area */}
          <div className="p-3 bg-white border-t border-gray-200 shrink-0">
            <form onSubmit={handleSend} className="flex relative">
              <input
                type="text"
                value={inputValue}
                onChange={(e) => setInputValue(e.target.value)}
                disabled={isLoading}
                placeholder="Ask anything — code, math, AI, or clinical..."
                className="w-full bg-gray-100 border-none rounded-full py-3 pl-4 pr-12 text-sm focus:ring-2 focus:ring-accent outline-none disabled:opacity-60"
              />
              <button
                type="submit"
                disabled={isLoading || !inputValue.trim()}
                aria-label="Send message"
                className="absolute right-2 top-1/2 transform -translate-y-1/2 w-8 h-8 bg-primary text-white rounded-full flex items-center justify-center hover:bg-opacity-90 transition-opacity disabled:opacity-50"
              >
                <Send size={14} className="ml-1" />
              </button>
            </form>
          </div>
        </div>
      )}
    </>
  );
};

export default ChatbotWidget;
