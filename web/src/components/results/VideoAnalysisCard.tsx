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
    <div className="flex flex-col gap-6 w-full">
      {/* 1. Main Result - Typography-led */}
      <div className="w-full bg-card border border-border rounded-lg p-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-border">
          <div className="space-y-1">
            <span className="text-[11px] font-mono uppercase text-muted-foreground">Cardiac Video Prediction</span>
            <div className="flex items-center gap-3">
              <h2 className="text-2xl sm:text-3xl font-semibold tracking-tight text-foreground">
                {isAbnormal ? "CHD Detected" : "Normal"}
              </h2>
              <span className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded text-xs font-medium border ${
                isAbnormal ? "border-destructive/30 text-destructive bg-destructive/10" : "border-emerald-500/30 text-emerald-500 bg-emerald-500/10"
              }`}>
                {isAbnormal ? <AlertTriangle className="w-3.5 h-3.5" /> : <CheckCircle2 className="w-3.5 h-3.5" />}
                {isAbnormal ? "Abnormal" : "Normal"}
              </span>
            </div>
          </div>

          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-mono font-medium text-foreground tabular-nums">
              {overallProb}%
            </span>
            <span className="text-xs text-muted-foreground">AI Confidence</span>
          </div>
        </div>
        
        <div className="pt-4 flex flex-wrap items-center gap-4 text-xs text-muted-foreground">
          <span>Duration: <strong className="font-mono text-foreground">{metadata?.durationSeconds ?? 0}s</strong></span>
          <span className="text-border">·</span>
          <span>Total Frames: <strong className="font-mono text-foreground">{metadata?.totalFrames ?? 0}</strong></span>
          <span className="text-border">·</span>
          <span>Sampled: <strong className="font-mono text-foreground">{frames.length} frames</strong></span>
        </div>
      </div>

      {/* 2. Frame Analysis - Timeline */}
      <div className="w-full bg-card border border-border rounded-lg p-5">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Sampled Frames</h3>
          <span className="text-xs text-muted-foreground">Select frame to inspect</span>
        </div>
        
        <div className="flex gap-2.5 overflow-x-auto pb-2 scrollbar-thin">
          {frames.map((frame, idx) => {
            const isSelected = idx === selectedFrameIdx
            const fChdVal = Number(frame.chdProbability ?? (frame.predictionClass === "CHD" ? frame.probability : 100 - frame.probability))
            
            return (
              <button
                key={idx}
                type="button"
                onClick={() => setSelectedFrameIdx(idx)}
                className={`shrink-0 flex flex-col text-left p-1.5 rounded-md transition-colors border ${
                  isSelected ? "border-foreground bg-secondary/80" : "border-border hover:border-foreground/30 bg-card"
                }`}
              >
                <div className="w-24 h-16 bg-black rounded overflow-hidden relative flex items-center justify-center mb-1.5">
                  {frame.imageUrl ? (
                    <img src={frame.imageUrl} className="w-full h-full object-cover" alt="" />
                  ) : (
                     <span className="text-[10px] font-mono text-muted-foreground">F{idx + 1}</span>
                  )}
                  {frame.timestampDisplay && (
                    <span className="absolute bottom-1 right-1 px-1 py-0.2 rounded bg-black/80 text-white text-[9px] font-mono">
                      {frame.timestampDisplay}
                    </span>
                  )}
                </div>
                <div className="text-[10px] font-mono text-muted-foreground">
                  Frame {(idx + 1).toString().padStart(2, '0')}
                </div>
                <div className="text-[11px] font-mono font-medium text-foreground">
                  {fChdVal.toFixed(1)}%
                </div>
              </button>
            )
          })}
        </div>
      </div>

      {/* 3. Selected Frame Viewer */}
      <div className="w-full bg-card border border-border rounded-lg p-5">
        <Tabs value={showGradCam ? "highlights" : "original"} onValueChange={(v) => setShowGradCam(v === "highlights")} className="w-full">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-3.5 border-b border-border gap-3 mb-4">
            <div>
              <h3 className="text-sm font-semibold tracking-tight text-foreground">
                Frame {selectedFrameIdx + 1} Inspection
              </h3>
            </div>
            <TabsList className="bg-secondary/60 rounded-md p-0.5 h-auto border border-border">
              <TabsTrigger value="original" className="px-2.5 py-1 rounded text-xs font-medium data-[state=active]:bg-background data-[state=active]:text-foreground data-[state=active]:shadow-xs transition-colors">
                <div className="flex items-center gap-1.5">
                  <ImageIcon className="w-3.5 h-3.5" />
                  Original
                </div>
              </TabsTrigger>
              <TabsTrigger value="highlights" disabled={!activeFrame?.gradcamOverlay} className="px-2.5 py-1 rounded text-xs font-medium data-[state=active]:bg-background data-[state=active]:text-foreground data-[state=active]:shadow-xs transition-colors disabled:opacity-40">
                <div className="flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5" />
                  AI Highlights
                </div>
              </TabsTrigger>
            </TabsList>
          </div>
          
          <div className="w-full h-[360px] md:h-[420px] bg-black rounded-md border border-border overflow-hidden relative flex items-center justify-center mb-4">
            {displayImg ? (
              <img src={displayImg} alt="Frame Viewer" className="max-w-full max-h-full block object-contain" />
            ) : (
              <span className="text-xs text-muted-foreground">Frame image not available</span>
            )}
          </div>

          <div className="p-3 rounded-md bg-secondary/30 border border-border flex items-center justify-between text-xs">
            <span className="text-muted-foreground">Frame Confidence</span>
            <span className="font-mono font-medium text-foreground">{activeConfVal.toFixed(1)}%</span>
          </div>
        </Tabs>
      </div>

      {/* 4. Frame Prediction Trend */}
      <div className="w-full bg-card border border-border rounded-lg p-5">
        <div className="flex items-center gap-2 mb-4">
          <TrendingUp className="w-3.5 h-3.5 text-muted-foreground" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">Per-Frame Prediction Trend</h3>
        </div>
        
        <div className="h-36 border-b border-border relative flex items-end gap-1.5 pb-2">
          {/* 50% Threshold line */}
          <div className="absolute inset-x-0 top-1/2 border-t border-dashed border-border pointer-events-none" />
          <span className="absolute left-0 top-[45%] text-[9px] font-mono text-muted-foreground">
            50%
          </span>
          
          {frames.map((f, i) => {
            const chdVal = Number(f.chdProbability ?? (f.predictionClass === "CHD" ? f.probability : 100 - f.probability))
            const isWarn = chdVal >= 50
            const heightPercent = Math.min(100, Math.max(8, chdVal))
            const isSelected = i === selectedFrameIdx

            return (
              <div 
                key={i} 
                className="flex-1 flex flex-col justify-end items-center h-full group relative cursor-pointer" 
                onClick={() => setSelectedFrameIdx(i)}
              >
                <div className="opacity-0 group-hover:opacity-100 absolute -top-7 text-[10px] font-mono bg-foreground text-background px-1.5 py-0.5 rounded pointer-events-none z-10">
                  {chdVal.toFixed(1)}%
                </div>
                <div 
                  className={`w-full max-w-[16px] rounded-t-xs transition-opacity ${
                    isWarn ? "bg-destructive" : "bg-emerald-500"
                  } ${isSelected ? "opacity-100 ring-1 ring-foreground" : "opacity-50 hover:opacity-90"}`}
                  style={{ height: `${heightPercent}%` }}
                />
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}
