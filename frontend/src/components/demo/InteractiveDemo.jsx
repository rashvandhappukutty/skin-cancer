import React, { useState, useRef, useEffect } from 'react';
import { Upload, FileImage, ShieldAlert, Loader, X } from 'lucide-react';
import GradCamMockup from './GradCamMockup';

const InteractiveDemo = () => {
  const [analyzing, setAnalyzing] = useState(false);
  const [resultReady, setResultReady] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const fileInputRef = useRef(null);

  const [analysisReport, setAnalysisReport] = useState(null);
  const [heatmapImage, setHeatmapImage] = useState(null);

  const handleAnalyze = async (e) => {
    e.preventDefault();
    if (!selectedFile) {
      alert("Please select a dermoscopic image first.");
      return;
    }
    setAnalyzing(true);
    
    try {
      const formData = new FormData();
      formData.append("image", selectedFile);
      formData.append("chatbot_data", JSON.stringify({
        age: 45, // Static for now or can read from refs
        gender: "unknown",
        uv_exposure: "severe"
      }));

      const rawApiUrl = import.meta.env.VITE_API_URL || "http://localhost:8000";
      const apiUrl = rawApiUrl.replace(/\/$/, "");
      const response = await fetch(`${apiUrl}/predict`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error("Network response was not ok");
      }

      const data = await response.json();
      setAnalysisReport(data.analysis_report || "No report generated.");
      setHeatmapImage(data.heatmap_overlay || null);
      setResultReady(true);
    } catch (error) {
      console.error("Error analyzing image:", error);
      alert("An error occurred during analysis. Make sure the backend is running and API key is valid.");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      const url = URL.createObjectURL(file);
      setPreviewUrl(url);
    }
  };

  const triggerFileInput = () => {
    fileInputRef.current.click();
  };

  const handleClearFile = (e) => {
    e.stopPropagation();
    setSelectedFile(null);
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setPreviewUrl(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  return (
    <section className="section-padding bg-background border-b border-gray-200">
      <div className="max-w-6xl mx-auto">
        <div className="mb-12 text-center">
          <h2 className="section-title">Interactive Model Demo</h2>
          <p className="section-subtitle">Experience the SKIN-FUSE multi-modal inference pipeline.</p>
          <div className="inline-flex items-center justify-center px-4 py-2 bg-yellow-100 text-yellow-800 rounded-md text-xs font-semibold mt-4 border border-yellow-200">
            <ShieldAlert size={14} className="mr-2" />
            Disclaimer: This is a research demonstration only. Not for clinical use.
          </div>
        </div>

        {!resultReady && (
          <div className="max-w-2xl mx-auto flex flex-col gap-6">
            {/* Upload Zone */}
            <div 
              onClick={!selectedFile ? triggerFileInput : undefined}
              className={`glass-card p-8 flex flex-col items-center justify-center border-2 border-dashed ${selectedFile ? 'border-accent' : 'border-gray-300 hover:border-accent'} transition-colors ${!selectedFile && 'cursor-pointer group'} h-[400px] relative`}
            >
              <input 
                type="file" 
                ref={fileInputRef} 
                onChange={handleFileSelect} 
                accept="image/jpeg, image/png, application/dicom" 
                className="hidden" 
              />
              
              {selectedFile ? (
                <div className="w-full h-full flex flex-col items-center justify-center relative">
                  <button 
                    onClick={handleClearFile}
                    className="absolute top-0 right-0 bg-red-100 text-red-600 p-2 rounded-full hover:bg-red-200 transition-colors z-10"
                    title="Remove image"
                  >
                    <X size={16} />
                  </button>
                  {previewUrl ? (
                    <img src={previewUrl} alt="Preview" className="max-w-full max-h-[250px] object-contain rounded-lg shadow-md mb-4" />
                  ) : (
                    <div className="w-24 h-24 bg-gray-100 rounded-full flex items-center justify-center mb-4">
                      <FileImage size={40} className="text-accent" />
                    </div>
                  )}
                  <p className="text-sm font-medium text-gray-700 truncate max-w-[80%]">{selectedFile.name}</p>
                  <p className="text-xs text-gray-400 mt-1">{(selectedFile.size / 1024 / 1024).toFixed(2)} MB</p>
                </div>
              ) : (
                <>
                  <div className="w-20 h-20 bg-gray-100 rounded-full flex items-center justify-center group-hover:bg-accent/10 transition-colors mb-4">
                    <Upload size={32} className="text-gray-400 group-hover:text-accent transition-colors" />
                  </div>
                  <h3 className="text-lg font-semibold text-gray-700 mb-2">Drag & drop dermoscopic image</h3>
                  <p className="text-sm text-gray-400 mb-6 text-center">Supported formats: JPG, PNG, DICOM (Max 10MB)</p>
                  <button className="btn-outline text-sm py-2 pointer-events-none">Select File</button>
                </>
              )}
            </div>

            <button 
              onClick={handleAnalyze}
              disabled={analyzing || !selectedFile}
              className={`w-full py-4 rounded-xl font-bold text-white transition-all flex justify-center items-center ${analyzing || !selectedFile ? 'bg-primary/50 cursor-not-allowed' : 'bg-primary hover:bg-primary/90 shadow-lg'}`}
            >
              {analyzing ? (
                <>
                  <Loader className="animate-spin mr-2" size={20} />
                  SKIN-FUSENet is surfing...
                </>
              ) : (
                'Run Image Analysis'
              )}
            </button>
          </div>
        )}

        {resultReady && (
          <div className="w-full flex flex-col items-center">
            <button 
              onClick={() => {
                setResultReady(false);
                setSelectedFile(null);
                setPreviewUrl(null);
              }}
              className="mb-8 text-sm text-gray-500 hover:text-primary transition-colors underline flex items-center"
            >
              ← Run another analysis
            </button>
            <div className="w-full max-w-5xl">
              <GradCamMockup report={analysisReport} heatmap={heatmapImage} />
            </div>
          </div>
        )}

      </div>
    </section>
  );
};

export default InteractiveDemo;
