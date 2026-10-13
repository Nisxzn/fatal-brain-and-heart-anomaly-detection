import { Cpu, Heart, Brain, Activity, Image as ImageIcon, Video, GitMerge } from "lucide-react"

export function ArchitectureDiagram() {
  return (
    <div className="w-full bg-card border rounded-lg p-6 md:p-12 overflow-x-auto">
      <div className="min-w-[600px] flex flex-col items-center justify-center font-mono">
        
        {/* Top Node */}
        <div className="bg-primary text-primary-foreground font-bold px-8 py-3 rounded-md shadow-sm mb-6 flex items-center gap-2">
          <Activity className="w-5 h-5" /> FATEL RISK V2
        </div>
        
        {/* First Branching */}
        <div className="w-px h-8 bg-border"></div>
        <div className="w-[400px] h-px bg-border flex justify-between relative">
          <div className="absolute left-0 -top-1 w-2 h-2 rounded-full bg-border"></div>
          <div className="absolute right-0 -top-1 w-2 h-2 rounded-full bg-border"></div>
        </div>
        
        <div className="flex w-[400px] justify-between">
          <div className="w-px h-8 bg-border"></div>
          <div className="w-px h-8 bg-border"></div>
        </div>

        {/* Pipelines */}
        <div className="flex w-[600px] justify-between items-start">
          
          {/* HEART Pipeline */}
          <div className="flex flex-col items-center w-1/2 group">
            <div className="bg-destructive/10 text-destructive border border-destructive/20 font-bold px-6 py-2 rounded-md mb-4 flex items-center gap-2 transition-transform group-hover:scale-105">
              <Heart className="w-4 h-4" /> HEART
            </div>
            
            <div className="w-px h-6 bg-border"></div>
            <div className="bg-muted px-4 py-2 rounded-md text-sm border hover:border-primary/50 cursor-default transition-colors">
              Anatomical Routing
            </div>
            
            <div className="w-px h-6 bg-border"></div>
            <div className="bg-muted px-4 py-2 rounded-md text-sm border hover:border-primary/50 cursor-default transition-colors">
              U-Net Localization
            </div>
            
            <div className="w-px h-6 bg-border"></div>
            <div className="bg-muted px-4 py-2 rounded-md text-sm border hover:border-primary/50 cursor-default transition-colors flex items-center gap-2">
              <Cpu className="w-4 h-4" /> EfficientNet-B0
            </div>
            
            <div className="w-px h-6 bg-border"></div>
            <div className="flex gap-2">
              <div className="bg-muted px-3 py-1.5 rounded-md text-xs border flex items-center gap-1"><ImageIcon className="w-3 h-3"/> Image</div>
              <div className="bg-muted px-3 py-1.5 rounded-md text-xs border flex items-center gap-1"><Video className="w-3 h-3"/> Video</div>
            </div>

            <div className="w-px h-6 bg-border"></div>
            <div className="bg-ai/10 text-ai border border-ai/20 font-bold px-6 py-2 rounded-md transition-transform group-hover:scale-105">
              Grad-CAM / Results
            </div>
          </div>

          {/* BRAIN Pipeline */}
          <div className="flex flex-col items-center w-1/2 group">
            <div className="bg-blue-500/10 text-blue-500 border border-blue-500/20 font-bold px-6 py-2 rounded-md mb-4 flex items-center gap-2 transition-transform group-hover:scale-105">
              <Brain className="w-4 h-4" /> BRAIN
            </div>
            
            <div className="w-px h-6 bg-border"></div>
            <div className="bg-muted px-4 py-2 rounded-md text-sm border hover:border-primary/50 cursor-default transition-colors flex items-center gap-2">
              <GitMerge className="w-4 h-4" /> Plane Recognition
            </div>
            
            <div className="w-px h-6 bg-border"></div>
            <div className="bg-muted px-4 py-2 rounded-md text-sm border hover:border-primary/50 cursor-default transition-colors">
              Brain Subplane
            </div>
            
            <div className="w-px h-6 bg-border"></div>
            <div className="bg-muted px-4 py-2 rounded-md text-sm border hover:border-primary/50 cursor-default transition-colors flex items-center gap-2">
              <Cpu className="w-4 h-4" /> Abnormality Model
            </div>
            
            <div className="w-px h-6 bg-border"></div>
            <div className="bg-muted px-4 py-2 rounded-md text-sm border hover:border-primary/50 cursor-default transition-colors flex items-center gap-2">
              <ImageIcon className="w-4 h-4" /> Image Analysis
            </div>

            <div className="w-px h-6 bg-border"></div>
            <div className="bg-ai/10 text-ai border border-ai/20 font-bold px-6 py-2 rounded-md transition-transform group-hover:scale-105">
              Grad-CAM / Results
            </div>
          </div>

        </div>
      </div>
    </div>
  )
}
