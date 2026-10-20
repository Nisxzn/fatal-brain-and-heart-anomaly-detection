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
    <div className="flex flex-col items-center w-full max-w-2xl mx-auto">
      <div className="w-full bg-card rounded-xl border border-border shadow-xs overflow-hidden">
        
        {/* Preview Area */}
        <div className="w-full h-[320px] sm:h-[360px] bg-black relative flex items-center justify-center">
          {file.url ? (
             file.isVideo ? (
                <video src={file.url} className="w-auto h-auto max-w-full max-h-full object-contain mx-auto" controls />
             ) : (
                <img src={file.url} alt="Uploaded ultrasound" className="w-auto h-auto max-w-full max-h-full object-contain mx-auto" />
             )
          ) : (
             <div className="flex flex-col items-center justify-center text-muted-foreground/60">
               {file.isVideo ? <FileVideo className="w-14 h-14 mb-3 stroke-[1.5]" /> : <ImageIcon className="w-14 h-14 mb-3 stroke-[1.5]" />}
               <span className="text-sm">Mock {file.isVideo ? "Video" : "Image"} Preview</span>
             </div>
          )}
          
          {/* Subtle Analysis Type Indicator */}
          <div className="absolute top-4 left-4 bg-black/75 backdrop-blur text-white text-xs font-semibold tracking-wide uppercase px-3 py-1.5 rounded-lg border border-white/10">
            {file.isVideo ? "Cardiac Video" : "Ultrasound Image"}
          </div>
        </div>

        {/* File Info Bar */}
        <div className="p-4 sm:p-5 border-t border-border flex flex-col sm:flex-row items-center justify-between gap-3">
          <div className="flex items-center gap-3 text-sm w-full sm:w-auto">
            <div className="font-semibold text-foreground truncate max-w-[260px]">{file.name}</div>
            <div className="text-muted-foreground font-mono uppercase text-xs">{file.type}</div>
            <div className="text-muted-foreground font-mono text-xs">{(file.size / (1024 * 1024)).toFixed(2)} MB</div>
          </div>
          
          <div className="flex items-center gap-2">
            <Button variant="ghost" size="sm" className="text-sm text-muted-foreground hover:text-foreground h-9 px-3 rounded-lg" onClick={onRemove}>
              Change file
            </Button>
            <Button variant="ghost" size="icon" className="h-9 w-9 text-muted-foreground hover:text-foreground rounded-lg" onClick={onRemove}>
              <X className="w-4 h-4" />
            </Button>
          </div>
        </div>

        {/* Video Mode Selection for Video uploads */}
        {file.isVideo && (
          <div className="p-5 bg-secondary/30 border-t border-border">
            <div className="text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-3">
              Sampling &amp; Analysis Mode
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <button
                type="button"
                onClick={() => setSamplingMode("enhanced")}
                className={`p-3.5 rounded-xl border text-left transition-colors cursor-pointer ${
                  samplingMode === "enhanced"
                    ? "bg-card border-foreground/30 shadow-xs text-foreground"
                    : "bg-card/50 border-border text-foreground hover:bg-card"
                }`}
              >
                <div className="flex items-center gap-2 text-sm font-semibold mb-1">
                  <Sparkles className="w-3.5 h-3.5 text-muted-foreground" />
                  Enhanced Mode
                  <span className="text-[10px] uppercase font-semibold tracking-wider bg-secondary text-muted-foreground px-2 py-0.5 rounded-md border border-border">Recommended</span>
                </div>
                <div className="text-xs text-muted-foreground leading-normal">
                  Adaptive uniform sampling (8–24 frames) with Grad-CAM AI highlights.
                </div>
              </button>

              <button
                type="button"
                onClick={() => setSamplingMode("research")}
                className={`p-3.5 rounded-xl border text-left transition-colors cursor-pointer ${
                  samplingMode === "research"
                    ? "bg-card border-foreground/30 shadow-xs text-foreground"
                    : "bg-card/50 border-border text-foreground hover:bg-card"
                }`}
              >
                <div className="flex items-center gap-2 text-sm font-semibold mb-1">
                  <BookOpen className="w-3.5 h-3.5 text-muted-foreground" />
                  Research Mode
                </div>
                <div className="text-xs text-muted-foreground leading-normal">
                  Strict 10-frame uniform sampling reproducing the Phase 8 benchmark.
                </div>
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Primary CTA */}
      <div className="mt-6 w-full max-w-xs">
        <Button 
          onClick={() => onAnalyze(file.isVideo ? samplingMode : undefined)} 
          className="w-full rounded-lg h-11 text-sm font-semibold gap-2 shadow-xs cursor-pointer"
        >
          Analyze Ultrasound <ArrowRight className="w-4 h-4" />
        </Button>
      </div>
    </div>
  )
}
