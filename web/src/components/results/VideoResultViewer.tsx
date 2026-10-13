import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card"
import type { VideoResult } from "@/lib/mock/results"
import { VideoViewer } from "@/components/analysis/VideoViewer"
import { FrameStrip } from "./FrameStrip"
import { TemporalChart } from "./TemporalChart"
import { Film } from "lucide-react"

interface VideoResultViewerProps {
  data: VideoResult
}

export function VideoResultViewer({ data }: VideoResultViewerProps) {
  return (
    <div className="space-y-6">
      <Card>
        <CardHeader className="pb-3 border-b">
          <CardTitle className="text-sm font-semibold flex items-center gap-2">
            <Film className="w-4 h-4 text-ai" /> Video Analysis Player
          </CardTitle>
        </CardHeader>
        <CardContent className="pt-6">
          <div className="h-[400px]">
            <VideoViewer url={data.videoUrl} />
          </div>
        </CardContent>
      </Card>
      
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <Card className="flex flex-col">
          <CardHeader className="pb-3 border-b">
            <CardTitle className="text-sm font-semibold">Temporal Processing</CardTitle>
          </CardHeader>
          <CardContent className="pt-6 flex-1">
            <FrameStrip frames={data.frames} />
          </CardContent>
        </Card>
        
        <div className="h-[300px] xl:h-auto">
          <TemporalChart frames={data.frames} />
        </div>
      </div>
    </div>
  )
}
