import React from 'react';
import Navbar from './components/Navbar';
import Footer from './components/Footer';

// Placeholder imports for sections (to be implemented next)
import HeroSection from './components/sections/HeroSection';
import PhaseOverview from './components/sections/PhaseOverview';
import PhaseOne from './components/sections/PhaseOne';
import PhaseTwo from './components/sections/PhaseTwo';
import PhaseThree from './components/sections/PhaseThree';
import PhaseFour from './components/sections/PhaseFour';
import PhaseFive from './components/sections/PhaseFive';
import MethodologySection from './components/sections/MethodologySection';
import InteractiveDemo from './components/demo/InteractiveDemo';
import ChatbotWidget from './components/chatbot/ChatbotWidget';

function App() {
  return (
    <div className="relative w-full min-h-screen">
      <Navbar />
      
      <main>
        <div id="overview"><HeroSection /></div>
        <PhaseOverview />
        <div id="phase1"><PhaseOne /></div>
        <div id="phase2"><PhaseTwo /></div>
        <div id="phase3"><PhaseThree /></div>
        <div id="phase4"><PhaseFour /></div>
        <div id="phase5"><PhaseFive /></div>
        <div id="methodology"><MethodologySection /></div>
        <div id="demo"><InteractiveDemo /></div>
      </main>

      <Footer />
      <ChatbotWidget />
    </div>
  );
}

export default App;
