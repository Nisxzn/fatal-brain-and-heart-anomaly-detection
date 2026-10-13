import { Maximize, ZoomIn, ZoomOut, RotateCcw } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"

interface ImageViewerProps {
  url?: string
  mode?: "original" | "segmentation" | "overlay" | "gradcam"
  type: "heart" | "brain"
}

export function ImageViewer({ url, mode = "original", type }: ImageViewerProps) {
  // Use a placeholder if no URL is provided (for demo purposes)
  const placeholderClass = type === "heart" 
    ? "bg-gradient-to-br from-zinc-900 to-red-950/20" 
    : "bg-gradient-to-br from-zinc-900 to-blue-950/20"

  return (
    <div className="relative w-full h-full min-h-[300px] flex flex-col bg-black rounded-lg overflow-hidden border">
      {/* Controls Bar */}
      <div className="absolute top-4 right-4 z-10 flex gap-2">
        <Button variant="secondary" size="icon" className="h-8 w-8 bg-black/50 text-white hover:bg-black/80 backdrop-blur-md">
          <ZoomIn className="h-4 w-4" />
        </Button>
        <Button variant="secondary" size="icon" className="h-8 w-8 bg-black/50 text-white hover:bg-black/80 backdrop-blur-md">
          <ZoomOut className="h-4 w-4" />
        </Button>
        <Button variant="secondary" size="icon" className="h-8 w-8 bg-black/50 text-white hover:bg-black/80 backdrop-blur-md">
          <RotateCcw className="h-4 w-4" />
        </Button>
        <Button variant="secondary" size="icon" className="h-8 w-8 bg-black/50 text-white hover:bg-black/80 backdrop-blur-md">
          <Maximize className="h-4 w-4" />
        </Button>
      </div>

      <div className="absolute top-4 left-4 z-10">
         <Badge variant="secondary" className="bg-black/50 text-white backdrop-blur-md border-white/20 uppercase tracking-widest text-[10px]">
           {mode}
         </Badge>
      </div>

      {/* Image Area */}
      <div className={`flex-1 flex items-center justify-center ${placeholderClass}`}>
        {url ? (
          <img src={url} alt="Ultrasound scan" className="max-w-full max-h-full object-contain" />
        ) : (
          <div className="text-white/20 font-mono text-sm border border-white/10 p-8 rounded-xl border-dashed">
            MOCK_ULTRASOUND_DATA
          </div>
        )}
      </div>

      {/* Metadata Bar */}
      <div className="h-8 bg-zinc-950 border-t border-white/10 flex items-center px-4 justify-between text-[10px] font-mono text-zinc-400">
        <div>1024x768 (8-bit grayscale)</div>
        <div>Zoom: 100%</div>
      </div>
    </div>
  )
}
