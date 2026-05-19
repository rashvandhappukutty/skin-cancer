import React from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceArea, ReferenceDot, Label } from 'recharts';

const PhaseOverview = () => {
  const data = [
    { phase: 'Phase I (ML Baseline)', accuracy: 94 },
    { phase: 'Phase II (CNN Only)', accuracy: 87 },
    { phase: 'Phase III (Static Fusion)', accuracy: 90 },
    { phase: 'Phase IV (Dynamic)', accuracy: 93 },
    { phase: 'Phase V (Final System)', accuracy: 94 }
  ];

  return (
    <section className="section-padding bg-background border-b border-gray-200">
      <div className="max-w-5xl mx-auto">
        <div className="text-center mb-12">
          <h2 className="section-title">Phase Progress Overview</h2>
          <p className="section-subtitle">Tracking system performance across five developmental phases</p>
        </div>

        <div className="glass-card p-6 md:p-10 h-[500px]">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data} margin={{ top: 40, right: 40, left: 20, bottom: 60 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e5e7eb" />
              <XAxis 
                dataKey="phase" 
                tick={{ fill: '#4B5563', fontSize: 12 }} 
                tickLine={false} 
                axisLine={{ stroke: '#cbd5e1' }}
                angle={-15}
                textAnchor="end"
              />
              <YAxis 
                domain={[80, 100]} 
                tick={{ fill: '#4B5563' }}
                tickLine={false}
                axisLine={false}
                tickFormatter={(val) => `${val}%`}
              />
              <Tooltip 
                contentStyle={{ borderRadius: '8px', border: 'none', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)' }}
                formatter={(value) => [`${value}%`, 'Accuracy']}
              />
              
              <ReferenceArea x1="Phase I (ML Baseline)" x2="Phase II (CNN Only)" fill="#F87171" fillOpacity={0.1} />
              
              <Line 
                type="stepAfter" 
                dataKey="accuracy" 
                stroke="#0F3460" 
                strokeWidth={3} 
                dot={{ r: 6, fill: '#1D9E75', strokeWidth: 2, stroke: '#fff' }} 
                activeDot={{ r: 8 }} 
                animationDuration={1500}
              />
              
              <ReferenceDot x="Phase II (CNN Only)" y={87} r={0} stroke="none">
                <Label value="Automation gap" position="bottom" fill="#D85A30" fontSize={14} fontWeight="bold" />
              </ReferenceDot>

              <ReferenceDot x="Phase IV (Dynamic)" y={93} r={0} stroke="none">
                <Label value="Hierarchical attention restores performance" position="top" fill="#1D9E75" fontSize={14} fontWeight="bold" offset={15} />
              </ReferenceDot>
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  );
};

export default PhaseOverview;
