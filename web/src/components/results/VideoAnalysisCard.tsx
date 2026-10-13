import { useState } from "react"
import type { VideoResult } from "@/lib/mock/results"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { AlertTriangle, CheckCircle2, TrendingUp, Sparkles, Image as ImageIcon } from "lucide-react"

interface VideoAnalysisCardProps {
  videoData?: VideoResult
  prediction: string
  probability: number
}

export function VideoAnalysisCard({ videoData, prediction, probability }: VideoAnalysisCardProps) {
  const frames = videoData?.frames || []
  const metadata = videoData?.metadata
  const [selectedFrameIdx, setSelectedFrameIdx] = useState<number>(0)
  const [showGradCam, setShowGradCam] = useState<boolean>(false)

  const overallPrediction = videoData?.videoPrediction || prediction || "CHD"
  const overallProb = Number(videoData?.videoProbability ?? probability ?? 61.8).toFixed(1)
  const isAbnormal = overallPrediction === "CHD" || overallPrediction === "Abnormal"

  const activeFrame = frames[selectedFrameIdx] || frames[0]
  const activeConfVal = activeFrame ? Number(activeFrame.confidence ?? activeFrame.probability) : 0
  
  const displayImg = showGradCam && activeFrame?.gradcamOverlay ? activeFrame.gradcamOverlay : activeFrame?.imageUrl

  return (
    <div className="flex flex-col gap-8 w-full">
      {/* 1. Main Result */}
      <div className="w-full bg-card border border-border rounded-[22px] shadow-sm p-8 text-center">
        <h2 className="text-sm font-semibold tracking-widest uppercase text-muted-foreground mb-4">
          Cardiac Video Analysis
        </h2>
        <div className="flex flex-col items-center justify-center gap-2 mb-6">
          <div className="p-3 rounded-2xl bg-secondary/30 mb-2">
            {isAbnormal ? <AlertTriangle className="w-8 h-8 text-status-abnormal" /> : <CheckCircle2 className="w-8 h-8 text-status-normal" />}
          </div>
          <h1 className={`text-4xl font-extrabold tracking-tight ${isAbnormal ? "text-status-abnormal" : "text-status-normal"}`}>
            {isAbnormal ? "CHD Detected" : "Normal"}
          </h1>
          <span className="text-3xl font-black tabular-nums">{overallProb}%</span>
          <span className="text-xs uppercase tracking-wider font-semibold text-muted-foreground mt-1">Video Prediction</span>
        </div>
        
        <div className="flex items-center justify-center gap-6 text-xs text-muted-foreground font-medium">
          <span className="bg-secondary px-3 py-1.5 rounded-lg border border-border/60">
            Duration: <strong className="text-foreground">{metadata?.durationSeconds ?? 0}s</strong>
          </span>
          <span className="bg-secondary px-3 py-1.5 rounded-lg border border-border/60">
            Total Frames: <strong className="text-foreground">{metadata?.totalFrames ?? 0}</strong>
          </span>
          <span className="bg-secondary px-3 py-1.5 rounded-lg border border-border/60">
            Sampled Frames: <strong className="text-foreground">{frames.length}</strong>
          </span>
        </div>
      </div>

      {/* 2. Frame Analysis - Timeline */}
      <div className="w-full bg-card border border-border rounded-[22px] shadow-sm p-6">
        <h3 className="text-sm font-bold tracking-tight text-foreground mb-4">Frame Analysis</h3>
        <div className="flex gap-3 overflow-x-auto pb-4 scrollbar-thin scrollbar-thumb-border/80">
          {frames.map((frame, idx) => {
            const isSelected = idx === selectedFrameIdx
            const fChdVal = Number(frame.chdProbability ?? (frame.predictionClass === "CHD" ? frame.probability : 100 - frame.probability))
            
            return (
              <button
                key={idx}
                type="button"
                onClick={() => setSelectedFrameIdx(idx)}
                className={`shrink-0 flex flex-col text-left p-2 rounded-xl transition-all border ${
                  isSelected ? "border-primary bg-primary/5 ring-1 ring-primary" : "border-border/60 hover:border-border bg-card"
                }`}
              >
                <div className="w-28 h-20 bg-black/90 rounded-lg overflow-hidden relative flex items-center justify-center mb-2">
                  {frame.imageUrl ? (
                    <img src={frame.imageUrl} className="w-full h-full object-cover" alt="" />
                  ) : (
                     <span className="text-[10px] font-mono text-muted-foreground">FRM {idx + 1}</span>
                  )}
                  {frame.timestampDisplay && (
                    <span className="absolute top-1 left-1 px-1 py-0.5 rounded bg-black/70 text-slate-300 text-[9px] font-mono">
                      {frame.timestampDisplay}
                    </span>
                  )}
                </div>
                <div className="text-xs font-mono text-muted-foreground mb-1">
                  Frame {(idx + 1).toString().padStart(2, '0')}
                </div>
                <div className="text-[10px] font-bold text-foreground">
                  Prob: {fChdVal.toFixed(1)}%
                </div>
              </button>
            )
          })}
        </div>
      </div>

      {/* 3. Selected Frame Viewer & Frame Confidence */}
      <div className="w-full bg-card border border-border rounded-[22px] shadow-sm p-6">
        <Tabs value={showGradCam ? "highlights" : "original"} onValueChange={(v) => setShowGradCam(v === "highlights")} className="w-full">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-6 border-b border-border/60 gap-4 mb-6">
             <div>
               <h3 className="text-sm font-bold tracking-tight text-foreground">
                  Frame AI Highlights
               </h3>
               <p className="text-xs text-muted-foreground mt-1">
                  See which areas influenced the AI prediction for this selected frame.
               </p>
             </div>
             <TabsList className="bg-secondary rounded-xl p-1 h-auto border border-border/60">
              <TabsTrigger value="original" className="px-4 py-2 rounded-lg text-xs font-semibold data-[state=active]:bg-card data-[state=active]:shadow-sm data-[state=active]:text-primary transition-all">
                <div className="flex items-center gap-2">
                  <ImageIcon className="w-3.5 h-3.5" />
                  Original
                </div>
              </TabsTrigger>
              <TabsTrigger value="highlights" disabled={!activeFrame?.gradcamOverlay} className="px-4 py-2 rounded-lg text-xs font-semibold data-[state=active]:bg-card data-[state=active]:shadow-sm data-[state=active]:text-primary transition-all disabled:opacity-50">
                <div className="flex items-center gap-2">
                  <Sparkles className="w-3.5 h-3.5" />
                  AI Highlights
                </div>
              </TabsTrigger>
            </TabsList>
          </div>
          
          <div className="w-full h-[360px] md:h-[460px] bg-black/90 rounded-2xl border border-border/50 overflow-hidden relative flex items-center justify-center mb-6">
            {displayImg ? (
              <img src={displayImg} alt="Frame Viewer" className="max-w-full max-h-full block object-contain" />
            ) : (
              <span className="text-xs text-muted-foreground italic">Frame image not available</span>
            )}
          </div>

          <div className="p-4 rounded-xl bg-secondary/30 border border-border/60 flex items-center justify-between">
            <span className="text-sm font-bold text-foreground">Frame AI Confidence</span>
            <span className="text-lg font-black tabular-nums text-foreground">{activeConfVal.toFixed(1)}%</span>
          </div>
        </Tabs>
      </div>

      {/* 4. Frame Prediction Trend */}
      <div className="w-full bg-card border border-border rounded-[22px] shadow-sm p-6">
        <div className="flex items-center gap-2 mb-6">
          <TrendingUp className="w-4 h-4 text-primary" />
          <h3 className="text-sm font-bold tracking-tight text-foreground">Frame Prediction Trend</h3>
        </div>
        
        <div className="h-48 border-b border-border relative flex items-end gap-1 pb-2">
          {/* 50% Threshold guideline */}
          <div className="absolute inset-x-0 top-1/2 border-t border-dashed border-border pointer-events-none" />
          <span className="absolute left-0 top-[45%] text-[9px] font-mono text-muted-foreground">
            50%
          </span>
          
          {frames.map((f, i) => {
            const chdVal = Number(f.chdProbability ?? (f.predictionClass === "CHD" ? f.probability : 100 - f.probability))
            const isWarn = chdVal >= 50
            const heightPercent = Math.min(100, Math.max(5, chdVal))
            const isSelected = i === selectedFrameIdx

            return (
              <div key={i} className="flex-1 flex flex-col justify-end items-center h-full group relative cursor-pointer" onClick={() => setSelectedFrameIdx(i)}>
                 <div className="opacity-0 group-hover:opacity-100 absolute -top-8 text-[10px] font-mono bg-foreground text-background px-2 py-1 rounded">
                   {chdVal.toFixed(1)}%
                 </div>
                 <div 
                   className={`w-full max-w-[20px] rounded-t-sm transition-all duration-300 ${isWarn ? "bg-status-abnormal" : "bg-status-normal"} ${isSelected ? "ring-2 ring-primary opacity-100" : "opacity-60 group-hover:opacity-100"}`}
                   style={{ height: `${heightPercent}%` }}
                 />
              </div>
            )
          })}
        </div>
      </div>

      {/* 5. Final Aggregated Video Prediction */}
      <div className="w-full bg-card border border-border rounded-[22px] shadow-sm p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
           <h3 className="text-sm font-bold tracking-tight text-foreground mb-1">Video Prediction</h3>
           <p className="text-xs text-muted-foreground">
             Based on the AI analysis of the sampled cardiac frames.
           </p>
        </div>
        <div className={`px-4 py-2.5 rounded-xl border font-bold text-sm flex items-center gap-2 ${
           isAbnormal ? "bg-status-abnormal/10 text-status-abnormal border-status-abnormal/20" : "bg-status-normal/10 text-status-normal border-status-normal/20"
        }`}>
          {isAbnormal ? <AlertTriangle className="w-4 h-4" /> : <CheckCircle2 className="w-4 h-4" />}
          {isAbnormal ? "CHD Detected" : "Normal"}
          <span className="font-mono tabular-nums bg-background/50 px-2 py-0.5 rounded-md ml-2">{overallProb}%</span>
        </div>
      </div>
    </div>
  )
}
