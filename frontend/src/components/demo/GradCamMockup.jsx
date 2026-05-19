import React from 'react';
import ReactMarkdown from 'react-markdown';

const GradCamMockup = ({ report, heatmap }) => {
  return (
    <div className="bg-white rounded-xl border border-gray-200 overflow-hidden shadow-lg mt-12 animate-fade-in-up">
      <div className="bg-primary px-4 py-3 border-b border-primary flex justify-between items-center">
        <h3 className="text-white font-semibold flex items-center">
          <div className="w-2 h-2 rounded-full bg-accent mr-2 animate-pulse"></div>
          SKIN-FUSE Comprehensive Analysis Report
        </h3>
        <span className="text-xs text-gray-300 font-mono">ID: PT-{Math.floor(Math.random() * 90000) + 10000}</span>
      </div>
      
      <div className="flex flex-col lg:flex-row">
        {/* Left Side: Heatmap Analysis Image */}
        <div className="w-full lg:w-2/5 bg-gray-50 border-b lg:border-b-0 lg:border-r border-gray-200 p-6 flex flex-col items-center">
          <h4 className="text-sm font-semibold text-gray-700 uppercase tracking-wider mb-6 w-full text-center border-b pb-2">Visual Attention Map</h4>
          
          <div className="relative w-full aspect-square max-w-[300px] rounded-lg overflow-hidden shadow-md bg-black">
            {heatmap ? (
              <img src={heatmap} alt="AI Heatmap Analysis" className="w-full h-full object-cover mix-blend-screen" />
            ) : (
              <div className="w-full h-full flex items-center justify-center text-gray-500 italic text-sm">
                No image data available
              </div>
            )}
            
            {/* Legend Overlay */}
            <div className="absolute bottom-2 left-2 right-2 bg-black/60 backdrop-blur-sm rounded p-2 text-[10px] text-white flex flex-col gap-1">
              <div className="flex justify-between">
                <span>Low Risk</span>
                <span>High Risk Area</span>
              </div>
              <div className="h-1.5 w-full rounded bg-gradient-to-r from-blue-500 via-green-400 via-yellow-400 to-red-600"></div>
            </div>
          </div>
          
          <p className="text-xs text-gray-500 text-center mt-6 max-w-[250px]">
            *Heatmap highlights regions with high color variance and border irregularity driving the AI's decision.
          </p>
        </div>

        {/* Right Side: Text Report */}
        <div className="w-full lg:w-3/5 p-8 flex flex-col">
          <h4 className="text-sm font-semibold text-gray-700 uppercase tracking-wider mb-6 border-b pb-2">Clinical Assessment</h4>
          
          <div className="prose prose-sm md:prose-base prose-blue max-w-none text-gray-700 flex-1 overflow-y-auto max-h-[500px] pr-2 custom-scrollbar">
            {report ? (
              <ReactMarkdown>{report}</ReactMarkdown>
            ) : (
              <p className="italic text-gray-500">No report generated. Please run the analysis.</p>
            )}
          </div>
          
          <div className="mt-8 pt-6">
            <button className="w-full py-3 rounded-lg border border-gray-300 text-gray-600 hover:bg-gray-50 hover:text-primary transition-colors font-medium text-sm flex items-center justify-center">
              Download Clinical PDF Report
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

export default GradCamMockup;
