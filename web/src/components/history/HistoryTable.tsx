import type { AnalysisResult } from "@/lib/mock/results"
import { format } from "date-fns"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Eye, FileText, Trash2, CheckCircle2, Clock, AlertCircle, XCircle } from "lucide-react"
import { useNavigate } from "react-router-dom"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"

interface HistoryTableProps {
  records: AnalysisResult[]
  onDelete: (id: string) => void
}

export function HistoryTable({ records, onDelete }: HistoryTableProps) {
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
    <div className="rounded-md border bg-card overflow-hidden">
      <Table>
        <TableHeader>
          <TableRow className="bg-muted/50 hover:bg-muted/50">
            <TableHead className="font-semibold">Date</TableHead>
            <TableHead className="font-semibold">ID & Input</TableHead>
            <TableHead className="font-semibold">Analysis</TableHead>
            <TableHead className="font-semibold">Prediction</TableHead>
            <TableHead className="font-semibold">Confidence</TableHead>
            <TableHead className="font-semibold">Status</TableHead>
            <TableHead className="text-right font-semibold">Actions</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {records.map((record) => {
            const isWarning = record.prediction === "CHD" || record.prediction === "Abnormal"
            const predictionColor = isWarning ? "text-status-abnormal" : "text-status-normal"
            
            return (
              <TableRow key={record.id} className="group cursor-pointer" onClick={() => navigate(`/results/${record.id}`)}>
                <TableCell className="whitespace-nowrap text-muted-foreground">
                  {format(new Date(record.date), "MMM d, yyyy")}
                </TableCell>
                <TableCell>
                  <div className="font-mono text-xs mb-1">{record.id}</div>
                  <Badge variant="outline" className="text-[10px] uppercase">{record.inputType}</Badge>
                </TableCell>
                <TableCell className="text-xs text-muted-foreground">
                  {record.pipeline}
                </TableCell>
                <TableCell>
                  <span className={`font-bold ${predictionColor}`}>{record.prediction}</span>
                </TableCell>
                <TableCell className="font-mono">
                  {record.probability > 0 ? `${record.probability.toFixed(1)}%` : "-"}
                </TableCell>
                <TableCell>
                  <div className="flex items-center gap-1.5 capitalize">
                    {getStatusIcon(record.status)}
                    <span className="text-sm">{record.status}</span>
                  </div>
                </TableCell>
                <TableCell className="text-right">
                  <div className="flex justify-end gap-2 opacity-0 group-hover:opacity-100 transition-opacity" onClick={e => e.stopPropagation()}>
                    <Button variant="ghost" size="icon" onClick={() => navigate(`/results/${record.id}`)} title="View Result">
                      <Eye className="w-4 h-4" />
                    </Button>
                    <Button variant="ghost" size="icon" onClick={() => navigate(`/report/${record.id}`)} title="View Report">
                      <FileText className="w-4 h-4" />
                    </Button>
                    <Button variant="ghost" size="icon" className="text-destructive hover:text-destructive hover:bg-destructive/10" onClick={() => onDelete(record.id)} title="Delete">
                      <Trash2 className="w-4 h-4" />
                    </Button>
                  </div>
                </TableCell>
              </TableRow>
            )
          })}
        </TableBody>
      </Table>
    </div>
  )
}
