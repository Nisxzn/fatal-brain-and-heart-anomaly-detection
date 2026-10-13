import type { AnalysisResult } from "@/lib/mock/results"
import { format } from "date-fns"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Eye, FileText, Trash2, CheckCircle2, Clock, AlertCircle, XCircle } from "lucide-react"
import { useNavigate } from "react-router-dom"
import { Card, CardContent } from "@/components/ui/card"

interface HistoryCardProps {
  records: AnalysisResult[]
  onDelete: (id: string) => void
}

export function HistoryCard({ records, onDelete }: HistoryCardProps) {
  const navigate = useNavigate()

  const getStatusIcon = (status: string) => {
    switch (status) {
      case "completed": return <CheckCircle2 className="w-4 h-4 text-primary" />
      case "processing": return <Clock className="w-4 h-4 text-ai" />
      case "uncertain": return <AlertCircle className="w-4 h-4 text-status-uncertain" />
      case "failed":
      case "invalid_segmentation": return <XCircle className="w-4 h-4 text-destructive" />
    }
  }

  return (
    <div className="flex flex-col gap-4">
      {records.map((record) => {
        const isWarning = record.prediction === "CHD" || record.prediction === "Abnormal"
        const predictionColor = isWarning ? "text-status-abnormal" : "text-status-normal"
        
        return (
          <Card key={record.id} className="cursor-pointer hover:border-primary/50 transition-colors" onClick={() => navigate(`/results/${record.id}`)}>
            <CardContent className="p-4">
              <div className="flex justify-between items-start mb-4">
                <div>
                  <div className="font-mono text-xs text-muted-foreground mb-1">{record.id}</div>
                  <Badge variant="outline" className="text-[10px] uppercase">{record.inputType}</Badge>
                </div>
                <div className="text-right">
                  <div className="text-xs text-muted-foreground">{format(new Date(record.date), "MMM d, yyyy")}</div>
                  <div className="flex items-center justify-end gap-1.5 capitalize text-xs mt-1">
                    {getStatusIcon(record.status)}
                    <span className="font-medium">{record.status}</span>
                  </div>
                </div>
              </div>
              
              <div className="flex justify-between items-end border-t pt-4 mb-4">
                <div>
                  <div className="text-[10px] uppercase tracking-widest text-muted-foreground mb-1">Prediction</div>
                  <div className={`font-bold text-lg ${predictionColor}`}>{record.prediction}</div>
                </div>
                <div className="text-right">
                  <div className="text-[10px] uppercase tracking-widest text-muted-foreground mb-1">Confidence</div>
                  <div className="font-mono text-lg">{record.probability > 0 ? `${record.probability.toFixed(1)}%` : "-"}</div>
                </div>
              </div>
              
              <div className="flex justify-end gap-2 border-t pt-4" onClick={e => e.stopPropagation()}>
                <Button variant="secondary" size="sm" onClick={() => navigate(`/results/${record.id}`)} className="flex-1">
                  <Eye className="w-4 h-4 mr-2" /> View
                </Button>
                <Button variant="outline" size="sm" onClick={() => navigate(`/report/${record.id}`)} className="flex-1">
                  <FileText className="w-4 h-4 mr-2" /> Report
                </Button>
                <Button variant="outline" size="sm" className="text-destructive hover:bg-destructive/10 shrink-0" onClick={() => onDelete(record.id)}>
                  <Trash2 className="w-4 h-4" />
                </Button>
              </div>
            </CardContent>
          </Card>
        )
      })}
    </div>
  )
}
