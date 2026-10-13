import { Card, CardContent } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import type { AnalysisResult } from "@/lib/mock/results"
import { Cpu, Activity, AlertCircle } from "lucide-react"

interface ResultSummaryProps {
  result: AnalysisResult
}

export function ResultSummary({ result }: ResultSummaryProps) {
  const isWarning = result.prediction === "CHD" || result.prediction === "Abnormal"
  const isUncertain = result.status === "uncertain"
  
  let colorClass = "text-status-normal"
  let bgClass = "bg-status-normal"
  
  if (isWarning) {
    colorClass = "text-status-abnormal"
    bgClass = "bg-status-abnormal"
  } else if (isUncertain) {
    colorClass = "text-status-uncertain"
    bgClass = "bg-status-uncertain"
  }

  return (
    <Card className="border-t-4 border-t-primary relative overflow-hidden shadow-md">
      {(isWarning || isUncertain) && (
        <div className="absolute top-0 right-0 p-4 opacity-[0.03] pointer-events-none">
          <Activity className={`w-40 h-40 ${colorClass}`} />
        </div>
      )}
      <CardContent className="p-5 md:p-6 relative z-10 flex flex-col justify-between h-full">
        <div className="flex justify-between items-start mb-4">
          <Badge variant="outline" className="text-[10px] uppercase tracking-wider font-semibold border-primary/20 text-primary bg-primary/5">
            AI Result
          </Badge>
          <div className="flex items-center gap-1.5 text-xs font-semibold text-muted-foreground bg-muted px-2.5 py-1 rounded-full">
            <Cpu className="w-3 h-3 text-blue-500" /> AI-assisted result
          </div>
        </div>
        
        <div className="flex-1 min-h-[200px] flex flex-col md:flex-row items-center justify-center gap-4 relative my-2">
          {result.base64Image ? (
            <div className="flex flex-col items-center flex-1 h-full justify-center group">
              <span className="text-[10px] uppercase tracking-widest text-muted-foreground font-semibold mb-2 group-hover:text-primary transition-colors">Input Image</span>
              <img 
                src={result.base64Image} 
                alt="Original Input" 
                className="max-h-[220px] max-w-full object-contain rounded-md shadow-md border hover:shadow-lg hover:scale-[1.02] transition-all duration-300"
              />
            </div>
          ) : null}
          
          {result.base64GradCam ? (
            <div className="flex flex-col items-center flex-1 h-full justify-center group">
              <span className="text-[10px] uppercase tracking-widest text-muted-foreground font-semibold mb-2 group-hover:text-primary transition-colors">AI Highlights</span>
              <img 
                src={result.base64GradCam} 
                alt="AI-generated visual explanation" 
                className="max-h-[220px] max-w-full object-contain rounded-md shadow-md border hover:shadow-lg hover:scale-[1.02] transition-all duration-300"
              />
            </div>
          ) : null}
          
          {!result.base64Image && !result.base64GradCam && (
            <div className="text-muted-foreground italic text-sm">
              Visual output not available
            </div>
          )}
        </div>
        
        <div className="space-y-4 mt-2 pt-4 border-t">
          <div className="flex justify-between items-end">
            <div>
              <p className="text-[10px] text-muted-foreground uppercase tracking-widest font-semibold mb-1">Prediction</p>
              <h2 className={`text-3xl md:text-4xl font-extrabold tracking-tight ${colorClass}`}>
                {result.prediction}
              </h2>
            </div>
            
            <div className="text-right">
              <p className="text-[10px] text-muted-foreground uppercase tracking-widest font-semibold mb-1" title="This percentage represents the model's confidence in its prediction. It should not be interpreted as the probability of a medical diagnosis.">AI Confidence</p>
              <h3 className="text-2xl md:text-3xl font-bold font-mono">
                {result.probability.toFixed(1)}%
              </h3>
            </div>
          </div>
          
          <div className="h-2 w-full bg-secondary rounded-full overflow-hidden">
            <div 
              className={`h-full transition-all ${bgClass}`}
              style={{ width: `${result.probability}%` }}
            />
          </div>
          <p className="text-[10px] text-muted-foreground italic text-right mt-1">This percentage represents the model's confidence in its prediction. It should not be interpreted as the probability of a medical diagnosis.</p>

          <div className="mt-6 p-4 bg-secondary/30 rounded-lg border">
            <h4 className="text-sm font-semibold mb-2">How did the AI arrive at this result?</h4>
            <p className="text-xs text-muted-foreground">
              The AI analyzes visual patterns in the uploaded ultrasound and generates a prediction based on patterns learned during model development.
            </p>
            <p className="text-xs text-muted-foreground mt-2">
              AI Highlights provide a visual indication of which image regions influenced that prediction.
            </p>
          </div>
        </div>

        {isUncertain && (
          <div className="mt-8 p-4 bg-status-uncertain/10 border border-status-uncertain/30 rounded-lg flex gap-3 text-sm text-status-uncertain-foreground">
            <AlertCircle className="w-5 h-5 shrink-0" />
            <p>
              The model pipeline could not confidently complete this analysis. This may be due to poor image quality, non-standard anatomical planes, or artifacts.
            </p>
          </div>
        )}
      </CardContent>
    </Card>
  )
}
