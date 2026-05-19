import React from 'react';

const MethodologySection = () => {
  const phases = [
    {
      num: 'I',
      name: 'Machine Learning Baseline',
      model: 'Random Forest',
      acc: '94%',
      insight: 'Clinical features provide high accuracy but fail to scale with complex visual patterns.'
    },
    {
      num: 'II',
      name: 'CNN Feature Extraction',
      model: 'ConvNeXt-T',
      acc: '87%',
      insight: 'Deep learning excels at visual patterns but suffers from an "automation gap" without clinical context.'
    },
    {
      num: 'III',
      name: 'Static Multi-Modal Fusion',
      model: 'Concatenation + FC',
      acc: '90%',
      insight: 'Combining modalities improves performance, but naive fusion is vulnerable to poor data quality in either stream.'
    },
    {
      num: 'IV',
      name: 'Dynamic Attention Fusion (SKIN-FUSE)',
      model: 'Hierarchical Gating',
      acc: '93%',
      insight: 'Dynamic gating intelligently shifts reliance between clinical and visual streams based on input quality.'
    },
    {
      num: 'V',
      name: 'Hybrid AI Deployment',
      model: 'SKIN-FUSE + Confidence',
      acc: '94%',
      insight: 'Calibrated confidence scores and explainable outputs (Grad-CAM) bridge the gap to clinical trust.'
    }
  ];

  return (
    <section className="section-padding bg-primary text-white">
      <div className="max-w-5xl mx-auto">
        <div className="mb-16 text-center">
          <h2 className="text-3xl md:text-4xl font-bold mb-2">Research Methodology</h2>
          <p className="text-gray-400">A five-phase progressive development framework</p>
        </div>

        <div className="relative border-l border-gray-700 ml-4 md:ml-0 md:space-y-12 space-y-8">
          {phases.map((phase, idx) => (
            <div key={idx} className="relative pl-8 md:pl-0 flex flex-col md:flex-row md:items-center w-full group">
              
              {/* Timeline dot */}
              <div className="absolute -left-2 md:left-1/2 md:-ml-2 top-0 md:top-1/2 md:-mt-2 w-4 h-4 rounded-full bg-accent border-4 border-primary z-10 group-hover:scale-150 transition-transform"></div>

              {/* Timeline connector (desktop) */}
              <div className="hidden md:block absolute left-1/2 top-0 bottom-[-3rem] w-px bg-gray-700 -z-10"></div>
              {idx === phases.length - 1 && <div className="hidden md:block absolute left-1/2 top-1/2 bottom-[-3rem] w-px bg-primary z-0"></div>}

              {/* Content Box */}
              <div className={`w-full md:w-1/2 ${idx % 2 === 0 ? 'md:pr-12 md:text-right' : 'md:pl-12 md:ml-auto'}`}>
                <div className="bg-white/5 border border-white/10 rounded-xl p-6 hover:bg-white/10 transition-colors backdrop-blur-sm">
                  <div className="text-accent font-bold mb-1">Phase {phase.num}</div>
                  <h3 className="text-xl font-bold mb-3">{phase.name}</h3>
                  
                  <div className="grid grid-cols-2 gap-4 mb-4 text-sm">
                    <div className="bg-black/20 p-2 rounded">
                      <div className="text-gray-400 text-xs uppercase mb-1">Key Model</div>
                      <div className="font-semibold">{phase.model}</div>
                    </div>
                    <div className="bg-black/20 p-2 rounded">
                      <div className="text-gray-400 text-xs uppercase mb-1">Peak Accuracy</div>
                      <div className="font-semibold text-accent">{phase.acc}</div>
                    </div>
                  </div>
                  
                  <p className="text-gray-400 text-sm italic border-l-2 border-accent pl-3 md:border-none md:pl-0">"{phase.insight}"</p>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};

export default MethodologySection;
