import React from 'react';
import { Activity, ExternalLink } from 'lucide-react';

const Footer = () => {
  return (
    <footer className="bg-primary text-white py-12 border-t border-gray-800">
      <div className="max-w-7xl mx-auto px-6 md:px-12 lg:px-24">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
          <div className="col-span-1">
            <div className="flex items-center mb-4">
              <Activity className="h-6 w-6 text-accent mr-2" />
              <span className="font-bold text-xl tracking-tight">SKIN-FUSE<span className="text-accent">Net</span></span>
            </div>
            <p className="text-gray-400 text-sm mb-4">
              SKIN-FUSE Net Research Framework
              <br />
              Hierarchical Attention-Based Multi-Modal Fusion for Early Melanoma Detection
            </p>
          </div>
          
          <div className="col-span-1">
            <h3 className="font-bold mb-4 text-gray-200">Data & Methodology</h3>
            <ul className="text-sm text-gray-400 space-y-2">
              <li>Dataset: ISIC 2019/2020</li>
              <li>N=96,000 augmented samples</li>
              <li>Framework: Phase I–V progressive development</li>
              <li className="text-accent flex items-center mt-2 cursor-pointer hover:underline">
                <ExternalLink size={14} className="mr-1" /> View Full Abstract
              </li>
            </ul>
          </div>
          
          <div className="col-span-1">
            <h3 className="font-bold mb-4 text-gray-200">Quick Links</h3>
            <ul className="text-sm text-gray-400 space-y-2">
              <li><a href="#overview" className="hover:text-accent transition-colors">Phase Progress</a></li>
              <li><a href="#phase1" className="hover:text-accent transition-colors">Methodology</a></li>
              <li><a href="#phase4" className="hover:text-accent transition-colors">Results</a></li>
              <li><a href="#demo" className="hover:text-accent transition-colors">Interactive Demo</a></li>
            </ul>
          </div>
        </div>
        
        <div className="mt-12 pt-8 border-t border-gray-800 text-center text-sm text-gray-500">
          <p>This is a research demonstration only. Not intended for actual clinical use.</p>
          <p className="mt-2">&copy; {new Date().getFullYear()} SKIN-FUSE Net Research Team.</p>
        </div>
      </div>
    </footer>
  );
};

export default Footer;
