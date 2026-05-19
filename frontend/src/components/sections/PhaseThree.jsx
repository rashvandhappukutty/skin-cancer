import React from 'react';
import { 
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, LabelList,
  ScatterChart, Scatter, ZAxis, ReferenceArea,
  PieChart, Pie
} from 'recharts';
import { ArrowRight, ArrowDown } from 'lucide-react';

const ModalityAblation = () => {
  const data = [
    { name: 'Clinical Only', acc: 78 },
    { name: 'Image Only', acc: 87 },
    { name: 'Fused', acc: 90 }
  ];

  return (
    <div className="h-64 relative">
      <h4 className="text-sm font-semibold mb-4 text-center">Modality Ablation</h4>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 20, right: 20, left: -20, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="name" tick={{fontSize: 10}} />
          <YAxis domain={[70, 100]} tick={{fontSize: 10}} />
          <Tooltip formatter={(val) => val + '%'} />
          <Bar dataKey="acc" radius={[4, 4, 0, 0]}>
            {data.map((entry, index) => (
              <Cell key={`cell-${index}`} fill={entry.name === 'Fused' ? '#1D9E75' : '#0F3460'} />
            ))}
            <LabelList dataKey="acc" position="top" formatter={(val) => val + '%'} fontSize={10} fill="#4B5563" />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      
      {/* Synergy gain annotation */}
      <div className="absolute top-[25%] right-[5%] bg-[#1D9E75]/10 border border-[#1D9E75] text-[#1D9E75] px-2 py-1 rounded text-xs font-bold animate-pulse">
        +3% synergy gain
      </div>
    </div>
  );
};

const TsneVisualization = () => {
  // Simulating t-SNE clusters
  // Left: overlapped. Right: separated.
  return (
    <div className="h-64 flex flex-col">
      <h4 className="text-sm font-semibold mb-2 text-center">t-SNE Visualization</h4>
      <div className="flex-1 flex items-center justify-between gap-4">
        
        {/* Phase II */}
        <div className="flex-1 bg-gray-50 border border-gray-200 rounded p-2 relative h-full flex flex-col items-center justify-center overflow-hidden">
          <span className="text-xs text-gray-500 absolute top-2 left-2">Phase II: Image Only</span>
          <div className="w-24 h-24 rounded-full border-2 border-dashed border-[#D85A30] absolute transform -translate-x-4"></div>
          <div className="w-24 h-24 rounded-full border-2 border-dashed border-[#0F3460] absolute transform translate-x-4"></div>
          <div className="z-10 flex text-[10px] gap-2">
            <div className="bg-[#D85A30] w-3 h-3 rounded-full opacity-70 mix-blend-multiply"></div>
            <div className="bg-[#0F3460] w-3 h-3 rounded-full opacity-70 mix-blend-multiply"></div>
            <div className="bg-[#D85A30] w-3 h-3 rounded-full opacity-70 mix-blend-multiply absolute top-1/3 left-1/2"></div>
            <div className="bg-[#0F3460] w-3 h-3 rounded-full opacity-70 mix-blend-multiply absolute bottom-1/3 right-1/2"></div>
          </div>
          <div className="absolute bottom-2 text-[10px] font-mono text-gray-400">Score: 0.42</div>
        </div>

        <ArrowRight className="text-gray-300" />

        {/* Phase III */}
        <div className="flex-1 bg-gray-50 border border-gray-200 rounded p-2 relative h-full flex flex-col items-center justify-center overflow-hidden">
          <span className="text-xs text-gray-500 absolute top-2 left-2">Phase III: Fused</span>
          <div className="w-20 h-20 rounded-full border-2 border-[#D85A30] absolute transform -translate-x-10"></div>
          <div className="w-20 h-20 rounded-full border-2 border-[#1D9E75] absolute transform translate-x-10"></div>
          <div className="z-10 flex justify-between w-full px-6">
            <div className="bg-[#D85A30] w-4 h-4 rounded-full"></div>
            <div className="bg-[#1D9E75] w-4 h-4 rounded-full"></div>
          </div>
          <div className="absolute bottom-2 text-[10px] font-mono text-[#1D9E75] font-bold">Score: 0.78</div>
        </div>

      </div>
      <p className="text-center text-xs text-gray-500 mt-2">Silhouette score improved from 0.42 → 0.78</p>
    </div>
  );
};

const ErrorReduction = () => {
  const data = [
    { name: 'Phase II', errors: 130 },
    { name: 'Phase III', errors: 100 }
  ];

  return (
    <div className="h-64 relative">
      <h4 className="text-sm font-semibold mb-4 text-center">Error Reduction</h4>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 30, right: 20, left: -20, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="name" tick={{fontSize: 10}} />
          <YAxis domain={[0, 150]} tick={{fontSize: 10}} />
          <Tooltip />
          <Bar dataKey="errors" fill="#D85A30" radius={[4, 4, 0, 0]} barSize={50}>
             {data.map((entry, index) => (
              <Cell key={`cell-${index}`} fillOpacity={index === 0 ? 0.6 : 1} />
            ))}
            <LabelList dataKey="errors" position="top" fontSize={10} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      
      <div className="absolute top-[30%] left-1/2 transform -translate-x-1/2 flex flex-col items-center">
        <ArrowDown size={16} className="text-[#D85A30]" />
        <span className="text-xs font-bold text-[#D85A30]">Δ −30 misdiagnoses</span>
      </div>
    </div>
  );
};

const ContributionRatio = () => {
  const data = [
    { name: 'Visual Features', value: 65, color: '#0F3460' },
    { name: 'Clinical Metadata', value: 35, color: '#D85A30' }
  ];

  return (
    <div className="h-64 flex flex-col items-center">
      <h4 className="text-sm font-semibold mb-2 text-center">Contribution Ratio</h4>
      <div className="flex-1 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              cx="50%"
              cy="50%"
              innerRadius={50}
              outerRadius={80}
              paddingAngle={2}
              dataKey="value"
              label={({name, value}) => `${value}%`}
              labelLine={false}
            >
              {data.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={entry.color} />
              ))}
            </Pie>
            <Tooltip />
          </PieChart>
        </ResponsiveContainer>
      </div>
      <div className="flex gap-4 text-xs justify-center mt-2">
        <div className="flex items-center"><div className="w-3 h-3 bg-[#0F3460] mr-1 rounded"></div>Visual (65%)</div>
        <div className="flex items-center"><div className="w-3 h-3 bg-[#D85A30] mr-1 rounded"></div>Clinical (35%)</div>
      </div>
    </div>
  );
};

const PhaseThree = () => {
  return (
    <section className="section-padding bg-gray-50 border-b border-gray-200">
      <div className="max-w-7xl mx-auto">
        <div className="mb-12 text-center md:text-right">
          <h2 className="section-title">Phase III: Multi-Modal Contextual Feature Fusion</h2>
          <p className="section-subtitle">Combining visual insights with clinical metadata through static fusion.</p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
          <div className="glass-card p-6 lg:col-span-1">
            <ModalityAblation />
          </div>
          <div className="glass-card p-6 lg:col-span-2">
            <TsneVisualization />
          </div>
          <div className="glass-card p-6 lg:col-span-1">
            <ErrorReduction />
          </div>
          <div className="glass-card p-6 lg:col-span-2 lg:col-start-2">
            <ContributionRatio />
          </div>
        </div>
      </div>
    </section>
  );
};

export default PhaseThree;
