import { useState } from "react"
import { FileVideo, Image as ImageIcon, ArrowRight, X, Sparkles, BookOpen } from "lucide-react"
import { Button } from "@/components/ui/button"
import type { UploadedFile } from "@/lib/mock/analysis"

interface FilePreviewProps {
  file: UploadedFile
  onRemove: () => void
  onAnalyze: (samplingMode?: "enhanced" | "research") => void
}

export function FilePreview({ file, onRemove, onAnalyze }: FilePreviewProps) {
  const [samplingMode, setSamplingMode] = useState<"enhanced" | "research">("enhanced")

  return (
    <div className="flex flex-col items-center w-full max-w-3xl mx-auto">
      <div className="w-full bg-card rounded-[24px] border border-border shadow-sm overflow-hidden">
        
        {/* Preview Area */}
        <div className="w-full h-[40vh] min-h-[250px] max-h-[400px] bg-slate-950 relative flex items-center justify-center">
          {file.url ? (
             file.isVideo ? (
                <video src={file.url} className="w-auto h-auto max-w-full max-h-full object-contain mx-auto" controls />
             ) : (
                <img src={file.url} alt="Uploaded ultrasound" className="w-auto h-auto max-w-full max-h-full object-contain mx-auto" />
             )
          ) : (
             <div className="flex flex-col items-center justify-center text-slate-500">
               {file.isVideo ? <FileVideo className="w-16 h-16 mb-4 opacity-50" /> : <ImageIcon className="w-16 h-16 mb-4 opacity-50" />}
               <span>Mock {file.isVideo ? "Video" : "Image"} Preview</span>
             </div>
          )}
          
          {/* Subtle Analysis Type Indicator */}
          <div className="absolute top-4 left-4 bg-black/40 backdrop-blur-md text-white text-[10px] font-semibold tracking-widest uppercase px-3 py-1.5 rounded-full border border-white/10">
            {file.isVideo ? "Cardiac Video Analysis" : "Ultrasound Image Analysis"}
          </div>
        </div>

        {/* File Info Bar */}
        <div className="p-4 px-6 border-t border-border flex flex-col sm:flex-row items-center justify-between gap-4">
          <div className="flex items-center gap-4 text-sm w-full sm:w-auto">
            <div className="font-semibold text-foreground truncate max-w-[200px]">{file.name}</div>
            <div className="text-muted-foreground font-mono text-xs uppercase">{file.type}</div>
            <div className="text-muted-foreground font-mono text-xs">{(file.size / (1024 * 1024)).toFixed(2)} MB</div>
          </div>
          
          <div className="flex items-center gap-2">
            <Button variant="ghost" size="sm" className="text-muted-foreground hover:text-foreground font-medium" onClick={onRemove}>
              Change file
            </Button>
            <Button variant="ghost" size="icon" className="text-muted-foreground hover:text-destructive hover:bg-destructive/10 rounded-full" onClick={onRemove}>
              <X className="w-4 h-4" />
            </Button>
          </div>
        </div>

        {/* Video Mode Selection for Video uploads */}
        {file.isVideo && (
          <div className="px-6 py-4 bg-secondary/30 border-t border-border">
            <div className="text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-2.5">
              Sampling &amp; Analysis Mode
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <button
                type="button"
                onClick={() => setSamplingMode("enhanced")}
                className={`p-3 rounded-xl border text-left transition-all ${
                  samplingMode === "enhanced"
                    ? "bg-primary/5 border-primary shadow-sm text-primary ring-1 ring-primary/20"
                    : "bg-card border-border text-foreground hover:bg-secondary"
                }`}
              >
                <div className="flex items-center gap-2 text-xs font-bold mb-1">
                  <Sparkles className="w-3.5 h-3.5" />
                  Enhanced Mode (Adaptive)
                  <span className="text-[10px] uppercase font-semibold tracking-wider bg-primary/10 text-primary px-1.5 py-0.5 rounded">Recommended</span>
                </div>
                <div className="text-[11px] text-muted-foreground leading-relaxed">
                  Adaptive uniform sampling (8–24 frames) based on duration, real per-frame probabilities, and Grad-CAM AI Highlights.
                </div>
              </button>

              <button
                type="button"
                onClick={() => setSamplingMode("research")}
                className={`p-3 rounded-xl border text-left transition-all ${
                  samplingMode === "research"
                    ? "bg-ai/5 border-ai shadow-sm text-ai ring-1 ring-ai/20"
                    : "bg-card border-border text-foreground hover:bg-secondary"
                }`}
              >
                <div className="flex items-center gap-2 text-xs font-bold mb-1">
                  <BookOpen className="w-3.5 h-3.5" />
                  Research Mode (10 Frames)
                </div>
                <div className="text-[11px] text-muted-foreground leading-relaxed">
                  Strict 10-frame uniform sampling reproducing the validated Phase 8 research benchmark.
                </div>
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Primary CTA */}
      <div className="mt-6 w-full max-w-sm">
        <Button 
          onClick={() => onAnalyze(file.isVideo ? samplingMode : undefined)} 
          className="w-full rounded-xl h-14 text-[15px] font-semibold shadow-sm transition-all hover:-translate-y-0.5"
        >
          Analyze Ultrasound <ArrowRight className="w-5 h-5 ml-2" />
        </Button>
      </div>
    </div>
  )
}
