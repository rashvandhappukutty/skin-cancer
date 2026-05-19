import React from 'react';
import { 
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceArea, ReferenceLine, Label,
  ScatterChart, Scatter, ZAxis, Cell,
  BarChart, Bar, ReferenceDot
} from 'recharts';

const AccuracyCurve = () => {
  const data = Array.from({length: 50}, (_, i) => {
    const epoch = i + 1;
    let train = 75 + (20 * (1 - Math.exp(-epoch / 5)));
    let val = 75 + (12 * (1 - Math.exp(-epoch / 5)));
    if (epoch > 12) {
      val = 87 - ((epoch - 12) * 0.1); // Starts dropping slightly due to overfitting
    }
    return { epoch, train, val };
  });

  return (
    <div className="h-64">
      <h4 className="text-sm font-semibold mb-4 text-center">Training vs Validation Accuracy</h4>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 10, left: -20, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="epoch" tick={{fontSize: 10}} />
          <YAxis domain={[70, 100]} tick={{fontSize: 10}} />
          <Tooltip formatter={(val) => val.toFixed(1) + '%'} />
          <ReferenceArea x1={12} x2={50} y1={80} y2={95} fill="#D85A30" fillOpacity={0.1} />
          <ReferenceLine x={12} stroke="#1D9E75" strokeDasharray="3 3">
            <Label value="Optimal weights" position="insideTopLeft" fill="#1D9E75" fontSize={10} />
          </ReferenceLine>
          <Line type="monotone" dataKey="train" stroke="#0F3460" name="Training" dot={false} strokeWidth={2} />
          <Line type="monotone" dataKey="val" stroke="#D85A30" name="Validation" dot={false} strokeWidth={2} />
          <text x="70%" y="40%" fill="#D85A30" fontSize="12" fontWeight="bold" textAnchor="middle">Overfitting zone</text>
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
};

const LossCurve = () => {
  const data = Array.from({length: 50}, (_, i) => {
    const epoch = i + 1;
    let train = 1.5 * Math.exp(-epoch / 5);
    let val = 1.2 * Math.exp(-epoch / 5) + 0.3;
    if (epoch > 12) {
      val = 0.5 + ((epoch - 12) * 0.02); // loss increases
    }
    return { epoch, train, val };
  });

  return (
    <div className="h-64">
      <h4 className="text-sm font-semibold mb-4 text-center">Training vs Validation Loss</h4>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 10, left: -20, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="epoch" tick={{fontSize: 10}} />
          <YAxis tick={{fontSize: 10}} />
          <Tooltip formatter={(val) => val.toFixed(2)} />
          <ReferenceLine x={12} stroke="#1D9E75" strokeDasharray="3 3">
            <Label value="Early stopping point" position="insideTopRight" fill="#1D9E75" fontSize={10} />
          </ReferenceLine>
          <Line type="monotone" dataKey="train" stroke="#0F3460" name="Training" dot={false} strokeWidth={2} />
          <Line type="monotone" dataKey="val" stroke="#D85A30" name="Validation" dot={false} strokeWidth={2} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
};

const ModelComplexityChart = () => {
  const data = [
    { name: 'EfficientNetB0', params: 5, acc: 85 },
    { name: 'DenseNet121', params: 8, acc: 84 },
    { name: 'ResNet50', params: 25, acc: 82 },
    { name: 'ConvNeXt-T', params: 28, acc: 87 },
    { name: 'VGG16', params: 138, acc: 79 }
  ];

  return (
    <div className="h-64">
      <h4 className="text-sm font-semibold mb-4 text-center">Model Complexity</h4>
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: -20 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis type="number" dataKey="params" name="Parameters (M)" domain={[0, 150]} tick={{fontSize: 10}}>
             <Label value="Parameters (Millions)" offset={-10} position="insideBottom" fontSize={10} />
          </XAxis>
          <YAxis type="number" dataKey="acc" name="Accuracy (%)" domain={[75, 90]} tick={{fontSize: 10}}>
            <Label value="Accuracy (%)" angle={-90} position="insideLeft" fontSize={10} style={{ textAnchor: 'middle' }} />
          </YAxis>
          <ZAxis type="number" dataKey="params" range={[100, 1000]} name="Params" />
          <Tooltip cursor={{ strokeDasharray: '3 3' }} formatter={(val) => val} />
          <Scatter name="Models" data={data} fill="#0F3460" fillOpacity={0.7}>
            {data.map((entry, index) => (
              <Cell key={`cell-${index}`} fill={entry.name === 'ConvNeXt-T' ? '#1D9E75' : '#0F3460'} />
            ))}
          </Scatter>
          <ReferenceArea x1={15} x2={40} y1={85} y2={90} fill="#1D9E75" fillOpacity={0.1} />
          <text x="30%" y="20%" fill="#1D9E75" fontSize="12" fontWeight="bold">Optimal Zone</text>
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
};

const ArchitectureBarChart = () => {
  const data = [
    { name: 'VGG16', acc: 79 },
    { name: 'InceptionV3', acc: 81 },
    { name: 'ResNet50', acc: 82 },
    { name: 'MobileNetV2', acc: 83 },
    { name: 'DenseNet121', acc: 84 },
    { name: 'EfficientNetB0', acc: 85 },
    { name: 'ConvNeXt-T', acc: 87 }
  ];

  return (
    <div className="h-64">
      <h4 className="text-sm font-semibold mb-4 text-center">CNN Architecture Comparison</h4>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 20, right: 10, left: -20, bottom: 25 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="name" tick={{fontSize: 9}} angle={-45} textAnchor="end" />
          <YAxis domain={[75, 90]} tick={{fontSize: 10}} />
          <Tooltip formatter={(val) => val + '%'} />
          <Bar dataKey="acc" radius={[4, 4, 0, 0]}>
            {data.map((entry, index) => (
              <Cell key={`cell-${index}`} fill={entry.name === 'ConvNeXt-T' ? '#0F3460' : '#cbd5e1'} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
};

const PhaseTwo = () => {
  return (
    <section className="section-padding bg-white border-b border-gray-200">
      <div className="max-w-7xl mx-auto">
        <div className="mb-12 text-center md:text-left">
          <h2 className="section-title">Phase II: Standardized Acquisition & CNN Feature Extraction</h2>
          <p className="section-subtitle">Evaluating deep learning architectures purely on visual data.</p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="glass-card p-6">
            <AccuracyCurve />
          </div>
          <div className="glass-card p-6">
            <LossCurve />
          </div>
          <div className="glass-card p-6">
            <ModelComplexityChart />
          </div>
          <div className="glass-card p-6">
            <ArchitectureBarChart />
          </div>
        </div>
      </div>
    </section>
  );
};

export default PhaseTwo;
