import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Database, ArrowRight } from "lucide-react"
import { useNavigate } from "react-router-dom"

export function EmptyResults() {
  const navigate = useNavigate()
  
  return (
    <Card className="border-dashed mt-8">
      <CardContent className="flex flex-col items-center justify-center p-24 text-center">
        <div className="w-16 h-16 rounded-full bg-muted flex items-center justify-center mb-6">
          <Database className="w-8 h-8 text-muted-foreground opacity-50" />
        </div>
        <h2 className="text-2xl font-bold mb-2">No analysis results yet</h2>
        <p className="text-muted-foreground mb-8 max-w-md">
          Upload an ultrasound image or cardiac video to begin an analysis and view the research outputs here.
        </p>
        <Button onClick={() => navigate('/analysis')} size="lg" className="gap-2">
          Start New Analysis <ArrowRight className="w-4 h-4" />
        </Button>
      </CardContent>
    </Card>
  )
}
