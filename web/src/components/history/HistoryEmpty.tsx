import { Card, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Database, ArrowRight } from "lucide-react"
import { useNavigate } from "react-router-dom"

export function HistoryEmpty() {
  const navigate = useNavigate()
  
  return (
    <Card className="border-dashed">
      <CardContent className="flex flex-col items-center justify-center p-24 text-center">
        <div className="w-16 h-16 rounded-full bg-muted flex items-center justify-center mb-6">
          <Database className="w-8 h-8 text-muted-foreground opacity-50" />
        </div>
        <h2 className="text-2xl font-bold mb-2">No analyses yet</h2>
        <p className="text-muted-foreground mb-8 max-w-md">
          Your completed research analyses will appear here.
        </p>
        <Button onClick={() => navigate('/analysis')} size="lg" className="gap-2">
          Start New Analysis <ArrowRight className="w-4 h-4" />
        </Button>
      </CardContent>
    </Card>
  )
}
