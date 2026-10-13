import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card"
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs"
import { ImageViewer } from "@/components/analysis/ImageViewer"
import { Layers, CheckCircle2, AlertCircle, XCircle } from "lucide-react"

interface SegmentationViewerProps {
  status?: "VALID" | "UNCERTAIN" | "INVALID"
  classes?: string[]
  originalUrl?: string
  overlayUrl?: string
}

export function SegmentationViewer({ status = "VALID", classes = ["Background", "LV", "MYO"], originalUrl, overlayUrl }: SegmentationViewerProps) {
  const getStatusDisplay = () => {
    switch (status) {
      case "VALID": return <div className="flex items-center gap-1.5 text-status-normal"><CheckCircle2 className="w-4 h-4" /> <span className="text-[10px] font-bold">Cardiac region detected</span></div>
      case "UNCERTAIN": return <div className="flex items-center gap-1.5 text-status-uncertain"><AlertCircle className="w-4 h-4" /> <span className="text-[10px] font-bold">Cardiac region could not be confidently identified</span></div>
      case "INVALID": return <div className="flex items-center gap-1.5 text-status-abnormal"><XCircle className="w-4 h-4" /> <span className="text-[10px] font-bold">Cardiac region could not be confidently identified</span></div>
    }
  }

  return (
    <Card className="h-full flex flex-col">
      <CardHeader className="pb-3 border-b">
        <div className="flex justify-between items-start">
          <div>
            <CardTitle className="text-sm font-semibold flex items-center gap-2">
              <Layers className="w-4 h-4 text-ai" /> Cardiac Region
            </CardTitle>
            <p className="text-xs text-muted-foreground mt-1">
              This visualization shows the region identified by the AI as the cardiac area of interest.
            </p>
          </div>
          <div className="bg-muted px-3 py-1.5 rounded flex items-center">
            {getStatusDisplay()}
          </div>
        </div>
      </CardHeader>
      <CardContent className="pt-6 flex-1 flex flex-col">
        <div className="flex gap-4 mb-4 flex-wrap">
          {classes.map((cls, i) => (
            <div key={cls} className="flex items-center gap-2 text-xs font-mono">
              <div className={`w-3 h-3 rounded-sm ${i === 0 ? 'bg-zinc-700' : i === 1 ? 'bg-blue-500/50' : 'bg-red-500/50'}`}></div>
              {cls}
            </div>
          ))}
        </div>

        <Tabs defaultValue="overlay" className="flex-1 flex flex-col">
          <TabsList className="mb-4">
            <TabsTrigger value="original" title="Original ultrasound image">Original</TabsTrigger>
            <TabsTrigger value="overlay" title="AI-assisted cardiac region localization">Cardiac Region</TabsTrigger>
          </TabsList>
          
          <TabsContent value="original" className="flex-1 m-0">
            <ImageViewer type="heart" mode="original" url={originalUrl} />
          </TabsContent>
          <TabsContent value="overlay" className="flex-1 m-0">
            <ImageViewer type="heart" mode="segmentation" url={overlayUrl} />
          </TabsContent>
        </Tabs>
      </CardContent>
    </Card>
  )
}
