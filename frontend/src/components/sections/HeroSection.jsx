import React from 'react';
import { ArrowDown, Upload, Activity } from 'lucide-react';

const HeroSection = () => {
  const metrics = [
    { label: 'Accuracy', value: '83%' },
    { label: 'Sensitivity', value: '93%' },
    { label: 'AUC', value: '0.98' },
    { label: 'False Negative Rate', value: '9%' }
  ];

  const scrollToDemo = () => {
    document.getElementById('demo')?.scrollIntoView({ behavior: 'smooth' });
  };

  const scrollToResearch = () => {
    document.getElementById('phase1')?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <section className="relative min-h-screen flex items-center justify-center overflow-hidden bg-gradient-to-br from-primary via-[#0F3460] to-[#0a2342] pt-20">
      {/* Background decorations */}
      <div className="absolute inset-0 z-0 opacity-20">
        <div className="absolute top-1/4 left-1/4 w-96 h-96 bg-accent rounded-full filter blur-[120px]"></div>
        <div className="absolute bottom-1/4 right-1/4 w-96 h-96 bg-primary rounded-full filter blur-[120px]"></div>
      </div>

      <div className="relative z-10 max-w-7xl mx-auto px-6 md:px-12 text-center animate-fade-in-up">
        <div className="inline-flex items-center px-4 py-2 rounded-full bg-white/5 border border-white/10 backdrop-blur-md mb-8">
          <Activity className="h-4 w-4 text-accent mr-2" />
          <span className="text-sm font-medium text-gray-300">Phase V Research Framework Now Live</span>
        </div>

        <h1 className="text-5xl md:text-7xl font-bold text-white mb-6 tracking-tight">
          SKIN-FUSE <span className="text-transparent bg-clip-text bg-gradient-to-r from-accent to-blue-400">Net</span>
        </h1>
        
        <p className="text-xl md:text-2xl text-gray-300 max-w-3xl mx-auto mb-12 font-light">
          Hierarchical Attention-Based Multi-Modal Fusion for Early Melanoma Detection
        </p>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-12 max-w-4xl mx-auto">
          {metrics.map((metric, idx) => (
            <div key={idx} className="bg-white/10 border border-white/20 rounded-xl backdrop-blur-md p-6 transform hover:-translate-y-1 transition-transform duration-300">
              <div className="text-3xl md:text-4xl font-bold text-white mb-2">{metric.value}</div>
              <div className="text-sm text-gray-300 uppercase tracking-wider">{metric.label}</div>
            </div>
          ))}
        </div>

        <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
          <button onClick={scrollToResearch} className="w-full sm:w-auto px-8 py-4 rounded-xl bg-accent text-white hover:bg-accent/90 transition-all font-semibold flex items-center justify-center">
            Explore Research
            <ArrowDown className="ml-2 h-5 w-5" />
          </button>
          
          <button onClick={scrollToDemo} className="w-full sm:w-auto px-8 py-4 rounded-xl border border-white/20 bg-white/5 text-white hover:bg-white/10 transition-all font-semibold backdrop-blur-sm flex items-center justify-center">
            <Upload className="mr-2 h-5 w-5" />
            Try Demo
          </button>
        </div>
      </div>
    </section>
  );
};

export default HeroSection;
