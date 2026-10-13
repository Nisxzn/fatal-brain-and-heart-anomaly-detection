import { Play, Maximize } from "lucide-react"
import { Button } from "@/components/ui/button"

interface VideoViewerProps {
  url?: string
}

export function VideoViewer({ url }: VideoViewerProps) {
  return (
    <div className="flex flex-col gap-2 w-full h-full min-h-[300px]">
      <div className="relative flex-1 bg-black rounded-lg overflow-hidden border flex items-center justify-center">
        {url ? (
          <video src={url} className="w-full h-full object-contain" />
        ) : (
          <div className="text-white/20 font-mono text-sm border border-white/10 p-8 rounded-xl border-dashed">
            MOCK_CARDIAC_VIDEO
          </div>
        )}
      </div>

      {/* Video Controls */}
      <div className="h-12 bg-card border rounded-lg flex items-center px-4 gap-4">
        <Button variant="ghost" size="icon" className="h-8 w-8">
          <Play className="h-4 w-4" />
        </Button>
        <div className="flex-1 h-2 bg-muted rounded-full overflow-hidden relative cursor-pointer">
          <div className="absolute left-0 top-0 bottom-0 w-1/3 bg-primary"></div>
        </div>
        <div className="text-xs font-mono text-muted-foreground">00:12 / 00:34</div>
        <Button variant="ghost" size="icon" className="h-8 w-8 ml-auto">
          <Maximize className="h-4 w-4" />
        </Button>
      </div>

      {/* Sampled Frames Strip */}
      <div className="mt-2">
        <div className="text-xs font-semibold text-muted-foreground uppercase tracking-widest mb-2">Sampled Frames (10)</div>
        <div className="flex gap-2 overflow-x-auto pb-2 scrollbar-thin">
          {Array.from({ length: 10 }).map((_, i) => (
            <div key={i} className={`shrink-0 w-16 h-16 bg-black rounded-md border-2 overflow-hidden flex items-center justify-center ${i === 3 ? "border-primary" : "border-transparent opacity-70 hover:opacity-100"}`}>
              <span className="text-[10px] text-white/50 font-mono">0{i+1}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
