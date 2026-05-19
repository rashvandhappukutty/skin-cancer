import React, { useState, useRef, useEffect } from 'react';
import { MessageSquare, X, Send, User, Bot, Activity } from 'lucide-react';

const ChatbotWidget = () => {
  const [isOpen, setIsOpen] = useState(false);
  const [messages, setMessages] = useState([
    { type: 'bot', text: "Hello! I'm SKIN-FUSE Assistant. Please upload a dermoscopic image or answer a few questions for a preliminary risk assessment." }
  ]);
  const [inputValue, setInputValue] = useState('');
  const messagesEndRef = useRef(null);

  useEffect(() => {
    if (messagesEndRef.current) {
      messagesEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, isOpen]);

  const handleSend = (e) => {
    e.preventDefault();
    if (!inputValue.trim()) return;

    const userMsg = inputValue.trim();
    setMessages(prev => [...prev, { type: 'user', text: userMsg }]);
    setInputValue('');

    // Rule-based responses
    setTimeout(() => {
      let botResponse = "I'm a research demo bot. You can ask me about 'accuracy', 'melanoma', 'risk', or 'results'.";
      const lower = userMsg.toLowerCase();
      
      if (lower.includes('age') || lower.includes('risk')) {
        botResponse = "Patient age and UV exposure history are key clinical risk factors. SKIN-FUSE weights these heavily when visual data is ambiguous.";
      } else if (lower.includes('accuracy') || lower.includes('results')) {
        botResponse = "SKIN-FUSE Net achieves 94% overall accuracy and a 98% AUC, significantly outperforming general practitioners (75%) and nearing expert dermatologists (95%).";
      } else if (lower.includes('melanoma')) {
        botResponse = "Melanoma is the most dangerous form of skin cancer. Early detection is crucial, which is why our multi-modal fusion approach aims to reduce false negatives.";
      } else if (lower.includes('upload')) {
         botResponse = "You can scroll up to the Interactive Demo section to upload an image and see our Grad-CAM explainability report.";
      }

      setMessages(prev => [...prev, { type: 'bot', text: botResponse }]);
    }, 800);
  };

  return (
    <>
      {/* Floating Button */}
      <button 
        onClick={() => setIsOpen(true)}
        className={`fixed bottom-6 right-6 w-14 h-14 bg-primary text-white rounded-full flex items-center justify-center shadow-2xl hover:scale-110 transition-transform z-50 ${isOpen ? 'hidden' : 'block'}`}
      >
        <MessageSquare size={24} />
      </button>

      {/* Chat Panel */}
      {isOpen && (
        <div className="fixed bottom-6 right-6 w-80 md:w-96 bg-white rounded-2xl shadow-2xl z-50 flex flex-col border border-gray-200 overflow-hidden animate-fade-in-up" style={{ height: '500px' }}>
          
          {/* Header */}
          <div className="bg-primary text-white p-4 flex justify-between items-center shrink-0">
            <div className="flex items-center">
              <Activity className="text-accent mr-2" size={20} />
              <div>
                <h3 className="font-bold text-sm">SKIN-FUSE Assistant</h3>
                <p className="text-xs text-accent">Research AI Demo</p>
              </div>
            </div>
            <button onClick={() => setIsOpen(false)} className="text-gray-300 hover:text-white transition-colors">
              <X size={20} />
            </button>
          </div>

          {/* Messages Area */}
          <div className="flex-1 overflow-y-auto p-4 bg-gray-50 space-y-4">
            {messages.map((msg, idx) => (
              <div key={idx} className={`flex ${msg.type === 'user' ? 'justify-end' : 'justify-start'}`}>
                <div className={`flex max-w-[80%] ${msg.type === 'user' ? 'flex-row-reverse' : 'flex-row'}`}>
                  <div className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 ${msg.type === 'user' ? 'bg-accent ml-2' : 'bg-primary mr-2'}`}>
                    {msg.type === 'user' ? <User size={14} className="text-white" /> : <Bot size={14} className="text-white" />}
                  </div>
                  <div className={`p-3 rounded-2xl text-sm shadow-sm ${msg.type === 'user' ? 'bg-accent text-white rounded-tr-none' : 'bg-white text-gray-800 border border-gray-100 rounded-tl-none'}`}>
                    {msg.text}
                  </div>
                </div>
              </div>
            ))}
            <div ref={messagesEndRef} />
          </div>

          {/* Input Area */}
          <div className="p-3 bg-white border-t border-gray-200 shrink-0">
            <form onSubmit={handleSend} className="flex relative">
              <input 
                type="text" 
                value={inputValue}
                onChange={(e) => setInputValue(e.target.value)}
                placeholder="Ask about the research..." 
                className="w-full bg-gray-100 border-none rounded-full py-3 pl-4 pr-12 text-sm focus:ring-2 focus:ring-accent outline-none"
              />
              <button 
                type="submit" 
                className="absolute right-2 top-1/2 transform -translate-y-1/2 w-8 h-8 bg-primary text-white rounded-full flex items-center justify-center hover:bg-opacity-90 transition-opacity"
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
