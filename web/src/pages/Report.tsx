import { useParams, useNavigate } from "react-router-dom"
import { MOCK_HISTORY_DB } from "@/lib/mock/history"
import { Button } from "@/components/ui/button"
import { 
  ArrowLeft, 
  Download, 
  ShieldAlert, 
  Printer, 
  FileText, 
  CheckCircle2, 
  AlertTriangle, 
  Sparkles, 
  Layers, 
  Compass,
  Calendar,
  Activity
} from "lucide-react"
import { format } from "date-fns"
import { toast } from "sonner"
import { useState, useEffect } from "react"
import { getAnalysisResult } from "@/api/analysis"
import type { AnalysisResult } from "@/lib/mock/results"
import { motion } from "framer-motion"

export function Report() {
  const { analysisId } = useParams()
  const navigate = useNavigate()
  
  const [isExporting, setIsExporting] = useState(false)
  const [record, setRecord] = useState<AnalysisResult | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    async function loadData() {
      if (import.meta.env.VITE_USE_MOCK_API === "true") {
        const mockRecord = MOCK_HISTORY_DB.find(r => r.id === analysisId) || MOCK_HISTORY_DB[0]
        setRecord(mockRecord as any)
        setLoading(false)
        return
      }
      if (!analysisId) {
        setRecord(MOCK_HISTORY_DB[0] as any)
        setLoading(false)
        return
      }
      try {
        setLoading(true)
        const res = await getAnalysisResult(analysisId)
        if (res) {
          setRecord(res)
        } else {
          const mockRecord = MOCK_HISTORY_DB.find(r => r.id === analysisId) || MOCK_HISTORY_DB[0]
          setRecord(mockRecord as any)
        }
      } catch (err) {
        const mockRecord = MOCK_HISTORY_DB.find(r => r.id === analysisId) || MOCK_HISTORY_DB[0]
        setRecord(mockRecord as any)
      } finally {
        setLoading(false)
      }
    }
    loadData()
  }, [analysisId])

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh]">
        <div className="w-8 h-8 border-2 border-primary border-t-transparent rounded-full animate-spin mb-3" />
        <p className="text-sm font-medium text-muted-foreground">Loading analysis report...</p>
      </div>
    )
  }

  if (!record) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh]">
        <FileText className="w-12 h-12 text-muted-foreground opacity-50 mb-4" />
        <h2 className="text-2xl font-bold mb-2 text-foreground">Report Not Found</h2>
        <p className="text-muted-foreground mb-6">The requested analysis report could not be located.</p>
        <Button onClick={() => navigate('/history')}>Return to History</Button>
      </div>
    )
  }

  const handleExport = () => {
    setIsExporting(true)
    setTimeout(() => {
      setIsExporting(false)
      toast.success("Print dialog opened for PDF export")
      window.print()
    }, 600)
  }

  const isBrain = record.inputType === "Brain Image"

  // Determine prediction & confidence
  let predictionText = ""
  let isNormal = false
  let isAbnormal = false
  let confidenceVal = 0

  if (isBrain) {
    predictionText = record.abnormality || record.prediction || "Normal"
    isNormal = predictionText === "Normal" || predictionText === "Healthy"
    isAbnormal = predictionText === "Abnormal"
    confidenceVal = Number(record.abnormalityConfidence ?? record.probability ?? 0)
  } else {
    const rawPred = record.prediction
    if (rawPred === "CHD" || rawPred === "Abnormal") {
      predictionText = "CHD Detected"
      isAbnormal = true
      isNormal = false
    } else if (rawPred === "Normal" || rawPred === "Healthy") {
      predictionText = "Normal"
      isNormal = true
      isAbnormal = false
    } else {
      predictionText = rawPred || "Normal"
      const lower = predictionText.toLowerCase()
      isNormal = lower === "normal" || lower === "healthy"
      isAbnormal = !isNormal
    }
    confidenceVal = Number(record.probability ?? 0)
  }

  let normalProb = 0
  let abnormalProb = 0

  if (isAbnormal) {
    abnormalProb = confidenceVal
    normalProb = Math.max(0, 100 - abnormalProb)
  } else {
    normalProb = confidenceVal
    abnormalProb = Math.max(0, 100 - normalProb)
  }

  const normalFormatted = Number(normalProb.toFixed(1))
  const abnormalFormatted = Number((100 - normalFormatted).toFixed(1))

  const segStatus = record.segmentationStatus || "VALID"
  const originalUrl = record.base64Image
  const gradcamUrl = record.base64GradCam
  const hasExplainability = Boolean(gradcamUrl)

  const planeText = record.anatomicalPlane || record.prediction || "Fetal Brain"
  const subplaneText = record.brainSubplane || "Trans-thalamic"

  return (
    <motion.div 
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-8"
    >
      
      {/* Top Action Toolbar (Hidden during print) */}
      <div className="flex flex-wrap justify-between items-center mb-8 gap-4 sticky top-0 bg-background/95 backdrop-blur z-20 py-3 border-b border-border print:hidden">
        <Button variant="ghost" onClick={() => navigate(-1)} className="gap-2 text-xs font-semibold text-muted-foreground">
          <ArrowLeft className="w-3.5 h-3.5" /> Back to Results
        </Button>
        <div className="flex items-center gap-2.5">
          <Button variant="outline" onClick={() => window.print()} className="gap-2 text-xs font-semibold rounded-xl border-border">
            <Printer className="w-3.5 h-3.5" /> Print Document
          </Button>
          <Button onClick={handleExport} disabled={isExporting} className="bg-primary hover:bg-primary/90 text-primary-foreground gap-2 text-xs font-semibold rounded-xl shadow-sm">
            <Download className="w-3.5 h-3.5" /> {isExporting ? "Preparing PDF..." : "Export PDF"}
          </Button>
        </div>
      </div>

      {/* Official Report Document */}
      <div className="bg-card border border-border rounded-[22px] p-8 md:p-12 shadow-sm space-y-10 print:border-none print:shadow-none print:p-0 print:m-0">
        
        {/* Document Header */}
        <div className="border-b border-border/60 pb-8 flex flex-col md:flex-row justify-between items-start md:items-center gap-6">
          <div>
            <div className="flex items-center gap-2 mb-2">
              <span className="text-xs uppercase font-bold tracking-widest text-primary">
                FetalSense AI
              </span>
            </div>
            <h1 className="text-2xl md:text-3xl font-black tracking-tight text-foreground">
              Analysis Report
            </h1>
            <p className="text-sm text-muted-foreground mt-1">
              AI-assisted fetal ultrasound analysis.
            </p>
          </div>

          <div className="flex flex-col md:items-end gap-2 text-right">
            <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-secondary text-xs font-mono font-bold text-foreground border border-border/50">
              ID: {record.id}
            </div>
            <div className="flex items-center gap-1 text-xs text-muted-foreground">
              <Calendar className="w-3.5 h-3.5" />
              <span>{format(new Date(record.date), "MMMM d, yyyy · HH:mm 'UTC'")}</span>
            </div>
          </div>
        </div>

        {/* 1. Analysis Overview */}
        <section className="space-y-4">
          <h2 className="text-sm font-bold uppercase tracking-wider text-muted-foreground flex items-center gap-2">
            <Activity className="w-4 h-4 text-primary" /> Analysis Overview
          </h2>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div className="p-4 rounded-xl bg-secondary/30 border border-border/60">
              <span className="text-[11px] uppercase tracking-wider font-semibold text-muted-foreground block mb-1">
                Prediction
              </span>
              <span className={`text-base font-extrabold flex items-center gap-1.5 ${isAbnormal ? "text-status-abnormal" : "text-status-normal"}`}>
                {isAbnormal ? <AlertTriangle className="w-4 h-4" /> : <CheckCircle2 className="w-4 h-4" />}
                {predictionText}
              </span>
            </div>
            <div className="p-4 rounded-xl bg-secondary/30 border border-border/60">
              <span className="text-[11px] uppercase tracking-wider font-semibold text-muted-foreground block mb-1">
                Confidence
              </span>
              <span className="text-base font-extrabold font-mono tabular-nums text-foreground">
                {confidenceVal.toFixed(1)}%
              </span>
            </div>
            <div className="p-4 rounded-xl bg-secondary/30 border border-border/60">
              <span className="text-[11px] uppercase tracking-wider font-semibold text-muted-foreground block mb-1">
                Analysis Type
              </span>
              <span className="text-sm font-bold text-foreground truncate block">
                {record.inputType}
              </span>
            </div>
            <div className="p-4 rounded-xl bg-secondary/30 border border-border/60">
              <span className="text-[11px] uppercase tracking-wider font-semibold text-muted-foreground block mb-1">
                Explainability
              </span>
              <span className="text-sm font-bold text-foreground flex items-center gap-1">
                <Sparkles className="w-3.5 h-3.5 text-primary" />
                {hasExplainability ? "Available" : "Not Available"}
              </span>
            </div>
          </div>
        </section>

        {/* 2. Probability & Confidence */}
        <section className="space-y-4">
          <h2 className="text-sm font-bold uppercase tracking-wider text-muted-foreground flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-primary" /> Probability Distribution
          </h2>

          <div className="p-6 rounded-2xl bg-secondary/30 border border-border/60">
            <div className="space-y-5">
              <div>
                <div className="flex justify-between items-center text-sm font-semibold mb-2">
                  <span className="flex items-center gap-2 text-foreground">
                    <span className="w-2.5 h-2.5 rounded-full bg-status-normal" /> Normal
                  </span>
                  <span className="font-mono text-status-normal font-bold">
                    {normalFormatted.toFixed(1)}%
                  </span>
                </div>
                <div className="h-2.5 w-full bg-secondary rounded-full overflow-hidden border border-border/30">
                  <div className="h-full bg-status-normal rounded-full" style={{ width: `${normalFormatted}%` }} />
                </div>
              </div>

              <div>
                <div className="flex justify-between items-center text-sm font-semibold mb-2">
                  <span className="flex items-center gap-2 text-foreground">
                    <span className="w-2.5 h-2.5 rounded-full bg-status-abnormal" /> {isBrain ? "Abnormal" : "CHD Detected"}
                  </span>
                  <span className="font-mono text-status-abnormal font-bold">
                    {abnormalFormatted.toFixed(1)}%
                  </span>
                </div>
                <div className="h-2.5 w-full bg-secondary rounded-full overflow-hidden border border-border/30">
                  <div className="h-full bg-status-abnormal rounded-full" style={{ width: `${abnormalFormatted}%` }} />
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* 3. Anatomical Standard Verification */}
        <section className="space-y-4">
          <h2 className="text-sm font-bold uppercase tracking-wider text-muted-foreground flex items-center gap-2">
            <Compass className="w-4 h-4 text-primary" /> {isBrain ? "Brain Analysis" : "Cardiac Region Analysis"}
          </h2>

          {isBrain ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="p-4 rounded-xl bg-secondary/30 border border-border/60">
                <span className="text-[11px] uppercase tracking-wider font-semibold text-muted-foreground block mb-1">
                  Anatomical Plane
                </span>
                <span className="text-lg font-bold text-foreground">{planeText}</span>
              </div>
              <div className="p-4 rounded-xl bg-secondary/30 border border-border/60">
                <span className="text-[11px] uppercase tracking-wider font-semibold text-muted-foreground block mb-1">
                  Brain Subplane
                </span>
                <span className="text-lg font-bold text-foreground">{subplaneText}</span>
              </div>
            </div>
          ) : (
            <div className="p-4 rounded-xl bg-secondary/30 border border-border/60 space-y-3 text-sm">
              <div className="flex justify-between items-center py-2 border-b border-border/40">
                <span className="text-muted-foreground">Cardiac Region Detection:</span>
                <span className="font-bold text-foreground">
                  {segStatus === "VALID" ? "Detected" : "Uncertain"}
                </span>
              </div>
            </div>
          )}
        </section>

        {/* 4. Visual Analysis & Highlights */}
        {originalUrl && (
          <section className="space-y-4 page-break-inside-avoid">
            <h2 className="text-sm font-bold uppercase tracking-wider text-muted-foreground flex items-center gap-2">
              <Layers className="w-4 h-4 text-primary" /> Visual Analysis
            </h2>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <div className="space-y-2">
                <span className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
                  Original Image
                </span>
                <div className="h-64 bg-black/90 rounded-2xl overflow-hidden border border-border/50 flex items-center justify-center">
                  <img src={originalUrl} alt="Original Scan" className="max-h-full max-w-full object-contain" />
                </div>
              </div>

              <div className="space-y-2">
                <span className="text-xs font-semibold text-primary uppercase tracking-wider flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5" /> AI Highlights
                </span>
                <div className="h-64 bg-black/90 rounded-2xl overflow-hidden border border-border/50 flex items-center justify-center relative">
                   {originalUrl && <img src={originalUrl} alt="" className="max-h-full max-w-full object-contain absolute inset-0 w-full h-full object-fill opacity-0 pointer-events-none" />}
                   {gradcamUrl ? (
                     <img src={gradcamUrl} alt="AI Highlights" className="max-h-full max-w-full object-contain" />
                   ) : (
                     <span className="text-xs text-muted-foreground">Not available</span>
                   )}
                </div>
              </div>
            </div>
          </section>
        )}

        {/* Interpretation & Sign-off */}
        <section className="pt-8 border-t border-border/60 page-break-inside-avoid">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-8 text-sm">
            <div>
              <p className="font-semibold text-foreground mb-6">Reviewing Specialist:</p>
              <div className="border-b border-border pb-1 mb-2"></div>
              <p className="text-[11px] text-muted-foreground uppercase tracking-wider font-semibold">Signature / Date</p>
            </div>
            <div>
              <p className="font-semibold text-foreground mb-6">Clinical Observations:</p>
              <div className="border-b border-border pb-1 mb-2"></div>
              <p className="text-[11px] text-muted-foreground uppercase tracking-wider font-semibold">Notes</p>
            </div>
          </div>
        </section>

        {/* Important Notice */}
        <div className="mt-8 p-4 rounded-2xl bg-secondary/30 border border-border/60 flex items-start gap-3 text-xs text-muted-foreground leading-relaxed">
          <ShieldAlert className="w-5 h-5 shrink-0 text-primary mt-0.5" />
          <p>
            <strong>IMPORTANT NOTICE:</strong> FetalSense AI is a research prototype. Its outputs (predictions, probabilities, highlights, and localizations) are provided for interpretability and educational purposes only. They do not constitute a clinical diagnosis or definitive medical assessment.
          </p>
        </div>
      </div>
    </motion.div>
  )
}
