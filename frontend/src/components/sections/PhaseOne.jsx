import React from 'react';
import { 
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, ResponsiveContainer, Cell,
  LineChart, Line, ScatterChart, Scatter, ZAxis, ReferenceLine, ReferenceDot, Label, ComposedChart
} from 'recharts';

const FeatureImportanceChart = () => {
  const data = [
    { name: 'Color Variance', value: 0.28, type: 'Visual' },
    { name: 'Border Asymmetry', value: 0.22, type: 'Visual' },
    { name: 'Patient Age', value: 0.18, type: 'Clinical' },
    { name: 'Texture Irreg.', value: 0.15, type: 'Visual' },
    { name: 'UV Exposure', value: 0.10, type: 'Clinical' },
    { name: 'Diameter', value: 0.07, type: 'Visual' },
  ];

  return (
    <div className="h-64">
      <h4 className="text-sm font-semibold mb-4 text-center">Feature Importance</h4>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 5, right: 20, left: 40, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" horizontal={true} vertical={false} />
          <XAxis type="number" domain={[0, 0.3]} />
          <YAxis dataKey="name" type="category" tick={{fontSize: 10}} width={80} />
          <RechartsTooltip formatter={(val) => val.toFixed(2)} />
          <Bar dataKey="value" radius={[0, 4, 4, 0]}>
            {data.map((entry, index) => (
              <Cell key={`cell-${index}`} fill={entry.type === 'Clinical' ? '#D85A30' : '#0F3460'} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
};

const ConfusionMatrix = () => {
  return (
    <div className="h-64 flex flex-col items-center">
      <h4 className="text-sm font-semibold mb-4 text-center">Confusion Matrix</h4>
      <div className="flex w-full h-full gap-4 items-center justify-center">
        <div className="grid grid-cols-2 gap-2 flex-grow">
          <div className="bg-[#1D9E75]/20 p-4 rounded text-center border border-[#1D9E75]">
            <div className="text-2xl font-bold text-primary">43,920</div>
            <div className="text-xs text-gray-500 uppercase">True Pos</div>
          </div>
          <div className="bg-[#D85A30]/20 p-4 rounded text-center border border-[#D85A30]">
            <div className="text-2xl font-bold text-primary">4,080</div>
            <div className="text-xs text-gray-500 uppercase">False Neg</div>
          </div>
          <div className="bg-[#D85A30]/20 p-4 rounded text-center border border-[#D85A30]">
            <div className="text-2xl font-bold text-primary">1,488</div>
            <div className="text-xs text-gray-500 uppercase">False Pos</div>
          </div>
          <div className="bg-[#1D9E75]/20 p-4 rounded text-center border border-[#1D9E75]">
            <div className="text-2xl font-bold text-primary">46,512</div>
            <div className="text-xs text-gray-500 uppercase">True Neg</div>
          </div>
        </div>
        <div className="flex flex-col gap-2 justify-center">
          <div className="bg-gray-100 px-3 py-2 rounded text-xs font-medium">Sens: 91.5%</div>
          <div className="bg-gray-100 px-3 py-2 rounded text-xs font-medium">Spec: 96.9%</div>
          <div className="bg-gray-100 px-3 py-2 rounded text-xs font-medium">Prec: 96.7%</div>
        </div>
      </div>
    </div>
  );
};

const RocCurve = () => {
  // Mock ROC curve data points
  const data = Array.from({length: 11}, (_, i) => {
    const fpr = i / 10;
    return {
      fpr,
      lr: fpr < 0.2 ? fpr * 3 : 0.6 + (fpr * 0.3),
      svm: fpr < 0.15 ? fpr * 4 : 0.7 + (fpr * 0.2),
      rf: fpr < 0.1 ? fpr * 8 : 0.85 + (fpr * 0.1),
      baseline: fpr
    };
  });

  return (
    <div className="h-64">
      <h4 className="text-sm font-semibold mb-4 text-center">ROC Curve</h4>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 5, right: 5, left: -20, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{fontSize: 10}} />
          <YAxis domain={[0, 1]} tick={{fontSize: 10}} />
          <RechartsTooltip />
          <Line type="monotone" dataKey="baseline" stroke="#94a3b8" strokeDasharray="5 5" dot={false} isAnimationActive={false} />
          <Line type="monotone" dataKey="lr" stroke="#9ca3af" name="LR (AUC=0.91)" dot={false} />
          <Line type="monotone" dataKey="svm" stroke="#6b7280" name="SVM (AUC=0.92)" dot={false} />
          <Line type="monotone" dataKey="rf" stroke="#0F3460" strokeWidth={3} name="RF (AUC=0.96)" dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
};

const ScatterPlotTime = () => {
  const data = [
    { name: 'Naïve Bayes', time: 5, acc: 86 },
    { name: 'Decision Tree', time: 8, acc: 90 },
    { name: 'Logistic Reg', time: 12, acc: 91 },
    { name: 'Random Forest', time: 45, acc: 94 },
    { name: 'SVM', time: 320, acc: 92 },
  ];

  return (
    <div className="h-64">
      <h4 className="text-sm font-semibold mb-4 text-center">Training Time vs Accuracy</h4>
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: -20 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis type="number" dataKey="time" name="Time (s)" scale="log" domain={[1, 1000]} tick={{fontSize: 10}} />
          <YAxis type="number" dataKey="acc" name="Accuracy (%)" domain={[80, 100]} tick={{fontSize: 10}} />
          <ZAxis type="category" dataKey="name" name="Model" />
          <RechartsTooltip cursor={{ strokeDasharray: '3 3' }} />
          <Scatter name="Models" data={data} fill="#1D9E75">
            {data.map((entry, index) => (
              <Cell key={`cell-${index}`} fill={entry.name === 'Random Forest' ? '#0F3460' : '#1D9E75'} />
            ))}
          </Scatter>
          <ReferenceDot x={45} y={94} r={12} stroke="#fbbf24" strokeWidth={2} fill="none">
            <Label value="Clinical Sweet Spot" position="top" fill="#fbbf24" fontSize={12} />
          </ReferenceDot>
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
};

const BoxPlotAge = () => {
  // Using a ComposedChart to simulate a box plot with bars
  const data = [
    { name: 'Benign', min: 20, max: 80, median: 42, bottom: 20, height: 60, medVal: 42 },
    { name: 'Malignant', min: 35, max: 90, median: 65, bottom: 35, height: 55, medVal: 65 }
  ];

  return (
    <div className="h-64">
      <h4 className="text-sm font-semibold mb-4 text-center">Patient Age Distribution</h4>
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} layout="vertical" margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
          <CartesianGrid strokeDasharray="3 3" horizontal={true} vertical={false}/>
          <XAxis type="number" domain={[0, 100]} tick={{fontSize: 10}} />
          <YAxis dataKey="name" type="category" tick={{fontSize: 10}} />
          <RechartsTooltip />
          <Bar dataKey="bottom" stackId="a" fill="transparent" />
          <Bar dataKey="height" stackId="a" barSize={20}>
            {data.map((entry, index) => (
              <Cell key={`cell-${index}`} fill={entry.name === 'Benign' ? '#1D9E75' : '#D85A30'} fillOpacity={0.6} />
            ))}
          </Bar>
          <Scatter dataKey="medVal">
             {data.map((entry, index) => (
              <Cell key={`cell-${index}`} fill={entry.name === 'Benign' ? '#1D9E75' : '#D85A30'} />
            ))}
          </Scatter>
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
};

const PhaseOne = () => {
  return (
    <section className="section-padding bg-gray-50 border-b border-gray-200">
      <div className="max-w-7xl mx-auto">
        <div className="mb-12">
          <h2 className="section-title">Phase I: Machine Learning Baseline</h2>
          <p className="section-subtitle">Evaluating traditional ML classifiers using hand-crafted clinical and visual features.</p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          <div className="glass-card p-6 lg:col-span-1">
            <FeatureImportanceChart />
          </div>
          <div className="glass-card p-6 lg:col-span-1">
            <ConfusionMatrix />
          </div>
          <div className="glass-card p-6 lg:col-span-1">
            <RocCurve />
          </div>
          <div className="glass-card p-6 lg:col-span-2 md:col-span-1">
            <ScatterPlotTime />
          </div>
          <div className="glass-card p-6 lg:col-span-1 md:col-span-1">
            <BoxPlotAge />
          </div>
        </div>
      </div>
    </section>
  );
};

export default PhaseOne;
