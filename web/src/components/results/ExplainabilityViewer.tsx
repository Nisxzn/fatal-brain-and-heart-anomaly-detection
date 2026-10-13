import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card"
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs"
import { ImageViewer } from "@/components/analysis/ImageViewer"
import { Eye, ShieldAlert } from "lucide-react"

interface ExplainabilityViewerProps {
  type: "heart" | "brain"
  originalUrl?: string
  gradcamUrl?: string
  overlayUrl?: string
}

export function ExplainabilityViewer({ type, originalUrl, gradcamUrl, overlayUrl }: ExplainabilityViewerProps) {
  return (
    <Card className="h-full flex flex-col">
      <CardHeader className="pb-3 border-b">
        <div className="flex justify-between items-start">
          <div>
            <CardTitle className="text-sm font-semibold flex items-center gap-2">
              <Eye className="w-4 h-4 text-ai" /> AI Highlights
            </CardTitle>
            <p className="text-xs text-muted-foreground mt-1">
              See which areas of the image influenced the AI prediction.
            </p>
          </div>
          <div className="bg-muted px-2 py-1 rounded text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
            Interpretability Aid
          </div>
        </div>
      </CardHeader>
      <CardContent className="pt-6 flex-1 flex flex-col">
        <Tabs defaultValue={type === "heart" ? "overlay" : "gradcam"} className="flex-1 flex flex-col">
          <TabsList className="mb-4">
            <TabsTrigger value="original" title="Original ultrasound image">Original</TabsTrigger>
            <TabsTrigger value="gradcam" title="Areas that influenced the AI prediction">AI Highlights</TabsTrigger>
            {type === "heart" && (
              <TabsTrigger value="overlay" title="AI-assisted cardiac region localization">Cardiac Region</TabsTrigger>
            )}
          </TabsList>
          
          <TabsContent value="original" className="flex-1 m-0">
            <ImageViewer type={type} mode="original" url={originalUrl} />
          </TabsContent>
          <TabsContent value="gradcam" className="flex-1 m-0">
            <ImageViewer type={type} mode="gradcam" url={gradcamUrl} />
          </TabsContent>
          <TabsContent value="overlay" className="flex-1 m-0">
            <ImageViewer type={type} mode="overlay" url={overlayUrl} />
          </TabsContent>
        </Tabs>
        
        <div className="mt-4 pt-4 border-t border-border/60 text-xs text-muted-foreground space-y-3">
          <div>
            <h4 className="font-semibold text-foreground mb-1">What are AI Highlights?</h4>
            <p className="leading-relaxed">
              AI Highlights show areas of the ultrasound image that contributed to the AI model's prediction. They help you understand what the model focused on when generating its result.
            </p>
          </div>
          <div className="flex items-start gap-2.5">
            <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5 text-muted-foreground" />
            <div>
              <h4 className="font-semibold text-foreground mb-1">Important</h4>
              <p className="leading-relaxed">
                These highlights are for interpretability only. They do not confirm a medical condition or represent definitive anatomical localization.
              </p>
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}
