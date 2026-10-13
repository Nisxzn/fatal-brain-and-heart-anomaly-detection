import { motion } from "framer-motion"
import { 
  BarChart3, 
  Brain, 
  Heart, 
  Film, 
  Sparkles, 
  Lightbulb, 
  CheckCircle2, 
  AlertTriangle 
} from "lucide-react"
import { MOCK_HISTORY_DB } from "@/lib/mock/history"
import { Link } from "react-router-dom"
import { Button } from "@/components/ui/button"
import { useState, useEffect } from "react"
import { getAnalysisHistory } from "@/api/analysis"
import type { AnalysisResult } from "@/lib/mock/results"

export function Insights() {
  const [history, setHistory] = useState<AnalysisResult[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    async function loadHistory() {
      if (import.meta.env.VITE_USE_MOCK_API === "true") {
        setHistory(MOCK_HISTORY_DB as any)
        setLoading(false)
        return
      }
      try {
        setLoading(true)
        const hist = await getAnalysisHistory()
        if (hist) {
          setHistory(hist)
        } else {
          setHistory(MOCK_HISTORY_DB as any)
        }
      } catch (err) {
        setHistory(MOCK_HISTORY_DB as any)
      } finally {
        setLoading(false)
      }
    }
    loadHistory()
  }, [])

  const total = history.length
  const heartCount = history.filter(r => r.inputType.includes("Heart") || r.inputType.includes("Cardiac Image")).length
  const brainCount = history.filter(r => r.inputType.includes("Brain")).length
  const videoCount = history.filter(r => r.inputType.includes("Cardiac Video")).length
  
  const recentResults = history.slice(0, 3)

  const heartPct = Math.round((heartCount / total) * 100)
  const brainPct = Math.round((brainCount / total) * 100)
  const videoPct = Math.round((videoCount / total) * 100)

  return (
    <motion.div 
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="max-w-5xl mx-auto px-6 py-8 space-y-12 pb-16"
    >
      <div>
        <h1 className="text-3xl font-bold tracking-tight text-foreground mb-2">Insights</h1>
        <p className="text-muted-foreground text-lg">
          A simple overview of your analysis patterns and FetalSense AI capabilities.
        </p>
      </div>
      
      {loading ? (
        <div className="text-center py-20 text-muted-foreground">
          Loading insights...
        </div>
      ) : (
        <>
          {/* 1. Analysis Overview */}
      <section>
        <h2 className="text-lg font-bold tracking-tight text-foreground mb-4 flex items-center gap-2">
          <BarChart3 className="w-5 h-5 text-primary" /> Analysis Overview
        </h2>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="p-5 bg-card border border-border rounded-2xl shadow-sm">
            <span className="text-sm font-semibold text-muted-foreground uppercase tracking-wider block mb-2">Total Analyses</span>
            <span className="text-3xl font-black text-foreground">{total}</span>
          </div>
          <div className="p-5 bg-card border border-border rounded-2xl shadow-sm">
            <span className="text-sm font-semibold text-primary uppercase tracking-wider flex items-center gap-1.5 mb-2">
              <Heart className="w-4 h-4" /> Heart
            </span>
            <span className="text-3xl font-black text-foreground">{heartCount}</span>
          </div>
          <div className="p-5 bg-card border border-border rounded-2xl shadow-sm">
            <span className="text-sm font-semibold text-ai uppercase tracking-wider flex items-center gap-1.5 mb-2">
              <Brain className="w-4 h-4" /> Brain
            </span>
            <span className="text-3xl font-black text-foreground">{brainCount}</span>
          </div>
          <div className="p-5 bg-card border border-border rounded-2xl shadow-sm">
            <span className="text-sm font-semibold text-emerald-500 uppercase tracking-wider flex items-center gap-1.5 mb-2">
              <Film className="w-4 h-4" /> Video
            </span>
            <span className="text-3xl font-black text-foreground">{videoCount}</span>
          </div>
        </div>
      </section>

      {/* 2. Analysis Patterns */}
      <section>
        <h2 className="text-lg font-bold tracking-tight text-foreground mb-4">Analysis Patterns</h2>
        <div className="p-6 bg-card border border-border rounded-2xl shadow-sm">
          <div className="flex h-8 w-full rounded-lg overflow-hidden mb-4">
            <div style={{ width: `${heartPct}%` }} className="bg-primary hover:opacity-90 transition-opacity" title={`Heart: ${heartPct}%`} />
            <div style={{ width: `${brainPct}%` }} className="bg-ai hover:opacity-90 transition-opacity" title={`Brain: ${brainPct}%`} />
            <div style={{ width: `${videoPct}%` }} className="bg-emerald-500 hover:opacity-90 transition-opacity" title={`Video: ${videoPct}%`} />
          </div>
          <div className="flex flex-wrap items-center gap-6 text-sm font-semibold text-muted-foreground">
            <div className="flex items-center gap-2"><span className="w-3 h-3 rounded-sm bg-primary" /> Heart Image ({heartPct}%)</div>
            <div className="flex items-center gap-2"><span className="w-3 h-3 rounded-sm bg-ai" /> Brain Image ({brainPct}%)</div>
            <div className="flex items-center gap-2"><span className="w-3 h-3 rounded-sm bg-emerald-500" /> Cardiac Video ({videoPct}%)</div>
          </div>
        </div>
      </section>

      {/* 3. Recent Results Snapshot */}
      <section>
        <h2 className="text-lg font-bold tracking-tight text-foreground mb-4">Recent Results Snapshot</h2>
        <div className="grid md:grid-cols-3 gap-4">
          {recentResults.map(r => {
            const isAbnormal = r.prediction === "CHD" || r.prediction === "Abnormal"
            const isBrain = r.inputType.includes("Brain")
            const isVideo = r.inputType.includes("Video")
            let predText = r.prediction
            if (isAbnormal) predText = isBrain ? "Abnormal" : "CHD Detected"
            else if (r.prediction === "Normal" || r.prediction === "Healthy") predText = "Normal"

            return (
              <div key={r.id} className="p-5 bg-card border border-border rounded-2xl shadow-sm flex flex-col justify-between">
                <div>
                  <div className="flex items-center gap-2 text-xs font-semibold text-muted-foreground mb-3">
                    {isVideo ? <Film className="w-4 h-4" /> : isBrain ? <Brain className="w-4 h-4" /> : <Heart className="w-4 h-4" />}
                    {r.inputType}
                  </div>
                  <div className={`text-lg font-bold flex items-center gap-2 mb-1 ${isAbnormal ? 'text-status-abnormal' : 'text-status-normal'}`}>
                    {isAbnormal ? <AlertTriangle className="w-5 h-5" /> : <CheckCircle2 className="w-5 h-5" />}
                    {predText}
                  </div>
                  <div className="text-sm font-mono text-muted-foreground">
                    Confidence: {Number(r.probability ?? 0).toFixed(1)}%
                  </div>
                </div>
                <Button variant="outline" size="sm" asChild className="mt-6 w-full rounded-xl">
                  <Link to={`/results/${r.id}`}>View Result</Link>
                </Button>
              </div>
            )
          })}
        </div>
      </section>

      {/* 4. AI Highlights */}
      <section>
        <h2 className="text-lg font-bold tracking-tight text-foreground mb-4 flex items-center gap-2">
          <Sparkles className="w-5 h-5 text-primary" /> FetalSense AI Capabilities
        </h2>
        <div className="grid md:grid-cols-2 gap-4">
          <div className="p-5 bg-secondary/30 border border-border/60 rounded-2xl">
            <h3 className="font-bold text-foreground mb-1">Heart Analysis</h3>
            <p className="text-sm text-muted-foreground">Analyzes single ultrasound frames for structural abnormalities using visual classification models.</p>
          </div>
          <div className="p-5 bg-secondary/30 border border-border/60 rounded-2xl">
            <h3 className="font-bold text-foreground mb-1">Brain Analysis</h3>
            <p className="text-sm text-muted-foreground">Classifies standard anatomical planes (e.g., Trans-thalamic) and predicts structural normality.</p>
          </div>
          <div className="p-5 bg-secondary/30 border border-border/60 rounded-2xl">
            <h3 className="font-bold text-foreground mb-1">Cardiac Video Analysis</h3>
            <p className="text-sm text-muted-foreground">Aggregates predictions across cine sequence frames to detect congenital heart defects (CHD).</p>
          </div>
          <div className="p-5 bg-secondary/30 border border-border/60 rounded-2xl">
            <h3 className="font-bold text-foreground mb-1">Explainable AI</h3>
            <p className="text-sm text-muted-foreground">Provides Grad-CAM overlays and U-Net segmentations to highlight regions contributing to predictions.</p>
          </div>
        </div>
      </section>

      {/* 5. Helpful Guidance */}
      <section>
        <h2 className="text-lg font-bold tracking-tight text-foreground mb-4 flex items-center gap-2">
          <Lightbulb className="w-5 h-5 text-amber-500" /> Helpful Guidance
        </h2>
        <div className="p-6 bg-amber-500/10 border border-amber-500/20 rounded-2xl">
          <ul className="space-y-3 text-sm font-medium text-amber-900 dark:text-amber-200">
            <li className="flex items-start gap-2">
              <span className="shrink-0 mt-0.5 w-1.5 h-1.5 rounded-full bg-amber-500" />
              Use clear, high-resolution ultrasound images for better analysis and more accurate predictions.
            </li>
            <li className="flex items-start gap-2">
              <span className="shrink-0 mt-0.5 w-1.5 h-1.5 rounded-full bg-amber-500" />
              For cardiac videos, ensure you upload a clear cine sequence that captures the entire cardiac cycle.
            </li>
            <li className="flex items-start gap-2">
              <span className="shrink-0 mt-0.5 w-1.5 h-1.5 rounded-full bg-amber-500" />
              AI highlights are provided for interpretability purposes only and do not replace professional clinical assessment.
            </li>
          </ul>
        </div>
      </section>
        </>
      )}
    </motion.div>
  )
}
