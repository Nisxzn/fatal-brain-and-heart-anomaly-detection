import { Layers, AlertCircle } from "lucide-react"
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"

interface SegmentationPanelProps {
  valid: boolean
  classes?: string[]
  message?: string
}

export function SegmentationPanel({ valid, classes = [], message }: SegmentationPanelProps) {
  return (
    <Card>
      <CardHeader className="pb-3 border-b">
        <div className="flex items-center justify-between">
          <CardTitle className="text-sm font-semibold flex items-center gap-2">
            <Layers className="h-4 w-4 text-primary" /> Cardiac Localization
          </CardTitle>
          <Badge variant={valid ? "default" : "destructive"} className={valid ? "bg-primary/20 text-primary hover:bg-primary/30" : ""}>
            {valid ? "VALID" : "INVALID"}
          </Badge>
        </div>
      </CardHeader>
      <CardContent className="pt-4 space-y-4">
        {valid ? (
          <div>
            <div className="text-xs text-muted-foreground uppercase tracking-widest mb-2 font-semibold">Detected Classes</div>
            <div className="flex flex-wrap gap-2">
              {classes.map(cls => (
                <Badge key={cls} variant="outline" className="font-mono text-xs">
                  {cls}
                </Badge>
              ))}
            </div>
            
            <div className="mt-4 p-3 bg-muted rounded-md border text-xs text-muted-foreground">
              U-Net successfully identified the cardiac region and generated a valid bounding mask for the classifier.
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center py-6 text-center text-muted-foreground space-y-3">
            <AlertCircle className="h-8 w-8 text-destructive opacity-50" />
            <p className="text-sm font-medium">{message || "The segmentation stage did not produce a valid localization for this input."}</p>
            <p className="text-xs">
              System can preserve image-only analysis path where applicable.
            </p>
          </div>
        )}
      </CardContent>
    </Card>
  )
}
