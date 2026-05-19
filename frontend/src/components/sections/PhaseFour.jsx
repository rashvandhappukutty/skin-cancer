import React from 'react';
import { 
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend, Cell,
  LineChart, Line, ReferenceArea, ReferenceLine, Label, LabelList
} from 'recharts';
import { ShieldAlert, ArrowDown } from 'lucide-react';

const AttentionWeights = () => {
  const data = [
    { name: 'Patient A (Clear Image)', image: 85, clinical: 15 },
    { name: 'Patient B (Blurry Image)', image: 45, clinical: 55 },
    { name: 'Patient C (High UV Risk)', image: 60, clinical: 40 }
  ];

  return (
    <div className="h-64">
      <h4 className="text-sm font-semibold mb-4 text-center">Dynamic Attention Weight Distribution</h4>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 20, right: 30, left: 30, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" horizontal={true} vertical={false} />
          <XAxis type="number" domain={[0, 100]} hide />
          <YAxis dataKey="name" type="category" tick={{fontSize: 10}} width={120} />
          <Tooltip formatter={(value) => `${value}%`} />
          <Legend iconType="circle" wrapperStyle={{fontSize: '10px'}} />
          <Bar dataKey="image" name="Image Focus" stackId="a" fill="#0F3460" barSize={30}>
            <LabelList dataKey="image" position="inside" formatter={(val) => `${val}%`} fill="#fff" fontSize={10} />
          </Bar>
          <Bar dataKey="clinical" name="Clinical Focus" stackId="a" fill="#D85A30">
            <LabelList dataKey="clinical" position="inside" formatter={(val) => `${val}%`} fill="#fff" fontSize={10} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <p className="text-center text-[10px] text-gray-500 mt-2 italic">"Adaptive gating shifts reliance based on data quality"</p>
    </div>
  );
};

const FalseNegativeRate = () => {
  const data = [
    { name: 'Phase III Static', fnr: 14 },
    { name: 'Phase IV Dynamic', fnr: 9 }
  ];

  return (
    <div className="h-64 relative">
      <h4 className="text-sm font-semibold mb-4 text-center">False Negative Rate</h4>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 30, right: 20, left: -20, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="name" tick={{fontSize: 10}} />
          <YAxis domain={[0, 20]} tick={{fontSize: 10}} formatter={(val) => `${val}%`} />
          <Tooltip formatter={(val) => `${val}%`} />
          <Bar dataKey="fnr" radius={[4, 4, 0, 0]} barSize={60}>
            {data.map((entry, index) => (
              <Cell key={`cell-${index}`} fill={index === 1 ? '#1D9E75' : '#D85A30'} />
            ))}
            <LabelList dataKey="fnr" position="top" formatter={(val) => `${val}%`} fontSize={12} fontWeight="bold" />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      
      <div className="absolute top-[20%] left-1/2 transform -translate-x-1/2 flex flex-col items-center">
        <ArrowDown size={16} className="text-[#1D9E75] animate-bounce" />
        <span className="text-xs font-bold text-[#1D9E75]">↓ 5% lethal error drop</span>
      </div>
    </div>
  );
};

const ConvergenceCurve = () => {
  const data = Array.from({length: 50}, (_, i) => {
    const epoch = i + 1;
    // single smooth downward-sloping loss curve
    const loss = 2.0 * Math.exp(-epoch / 8) + 0.1;
    return { epoch, loss };
  });

  return (
    <div className="h-64">
      <h4 className="text-sm font-semibold mb-4 text-center">Convergence Curve</h4>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 10, left: -20, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="epoch" tick={{fontSize: 10}} />
          <YAxis tick={{fontSize: 10}} />
          <Tooltip formatter={(val) => val.toFixed(3)} />
          <ReferenceArea x1={1} x2={20} fill="#0F3460" fillOpacity={0.05} />
          <ReferenceArea x1={30} x2={50} fill="#1D9E75" fillOpacity={0.05} />
          <Line type="monotone" dataKey="loss" stroke="#0F3460" dot={false} strokeWidth={3} />
          <text x="20%" y="20%" fill="#0F3460" fontSize="10" fontWeight="bold">Rapid feature acquisition</text>
          <text x="75%" y="60%" fill="#1D9E75" fontSize="10" fontWeight="bold">Stability reached</text>
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
};

const HyperparameterTuning = () => {
  const data = [
    { lr: 0.00001, acc: 75, logLr: -5 },
    { lr: 0.0001, acc: 84, logLr: -4 },
    { lr: 0.001, acc: 93, logLr: -3 },
    { lr: 0.01, acc: 88, logLr: -2 },
    { lr: 0.1, acc: 78, logLr: -1 }
  ];

  return (
    <div className="h-64">
      <h4 className="text-sm font-semibold mb-4 text-center">Hyperparameter Tuning</h4>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 20, right: 20, left: 0, bottom: 20 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis 
            dataKey="logLr" 
            tickFormatter={(val) => `10^${val}`}
            tick={{fontSize: 10}}
          />
          <YAxis domain={[70, 95]} tick={{fontSize: 10}} />
          <Tooltip formatter={(val) => `${val}%`} labelFormatter={(val) => `LR: 10^${val}`} />
          <Line type="monotone" dataKey="acc" stroke="#D85A30" strokeWidth={2} activeDot={{ r: 8 }} />
          <ReferenceLine x={-3} stroke="#1D9E75" strokeDasharray="3 3">
             <Label value="Optimal LR" position="top" fill="#1D9E75" fontSize={10} />
          </ReferenceLine>
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
};

const LayerWiseBreakdown = () => {
  const data = [
    { block: 'Block 1', var: 0.85, label: 'Raw edges/colors' },
    { block: 'Block 2', var: 0.50, label: 'Texture patterns' },
    { block: 'Block 3', var: 0.25, label: 'Lesion geometry' },
    { block: 'Block 4', var: 0.10, label: 'Diagnostic concepts' }
  ];

  return (
    <div className="h-64 relative">
      <h4 className="text-sm font-semibold mb-4 text-center">Layer-wise Feature Map Variance</h4>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 20, right: 20, left: -20, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="block" tick={{fontSize: 10}} />
          <YAxis domain={[0, 1.0]} tick={{fontSize: 10}} />
          <Tooltip />
          <Line type="monotone" dataKey="var" stroke="#0F3460" strokeWidth={2} dot={{ r: 6, fill: '#1D9E75', strokeWidth: 2, stroke: '#fff' }}>
             <LabelList dataKey="label" position="top" offset={10} fontSize={10} fill="#4B5563" />
          </Line>
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
};

const PhaseFour = () => {
  return (
    <section className="section-padding bg-white border-b border-gray-200">
      <div className="max-w-7xl mx-auto">
        <div className="mb-12 text-center relative">
          <div className="inline-flex items-center justify-center px-4 py-1 rounded-full bg-[#1D9E75]/10 text-[#1D9E75] border border-[#1D9E75]/20 text-sm font-bold mb-4">
            <ShieldAlert className="w-4 h-4 mr-2" />
            Core Scientific Contribution
          </div>
          <h2 className="section-title">Phase IV: SKIN-FUSE Net — Hierarchical Attention-Based Fusion</h2>
          <p className="section-subtitle">Dynamic gating network that intelligently weights inputs based on quality.</p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          <div className="glass-card p-6 lg:col-span-2">
            <AttentionWeights />
          </div>
          <div className="glass-card p-6 lg:col-span-1">
            <FalseNegativeRate />
          </div>
          <div className="glass-card p-6 lg:col-span-1">
            <ConvergenceCurve />
          </div>
          <div className="glass-card p-6 lg:col-span-1">
            <HyperparameterTuning />
          </div>
          <div className="glass-card p-6 lg:col-span-1">
            <LayerWiseBreakdown />
          </div>
        </div>
      </div>
    </section>
  );
};

export default PhaseFour;
