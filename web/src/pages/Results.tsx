import { useState, useEffect } from "react"
import { useParams, useNavigate } from "react-router-dom"
import { MOCK_RESULTS_DB } from "@/lib/mock/results"
import type { AnalysisResult } from "@/lib/mock/results"
import { ResultHeader } from "@/components/results/ResultHeader"
import { MainResultCard } from "@/components/results/MainResultCard"
import { ImageViewer } from "@/components/results/ImageViewer"
import { AnalysisSummaryCard } from "@/components/results/AnalysisSummaryCard"
import { AiExplanationCard } from "@/components/results/AiExplanationCard"
import { VideoAnalysisCard } from "@/components/results/VideoAnalysisCard"
import { TechnicalDetails } from "@/components/results/TechnicalDetails"
import { EmptyResults } from "@/components/results/EmptyResults"
import { Button } from "@/components/ui/button"
import { FileText, ArrowLeft, RefreshCw } from "lucide-react"
import { PageHeader } from "@/components/layout/PageHeader"
import { getAnalysisResult } from "@/api/analysis"
import { motion } from "framer-motion"
import { useSettings } from "@/context/settings-context"

export function Results() {
  const { analysisId } = useParams()
  const navigate = useNavigate()
  const { settings } = useSettings()


  const initialIndex = analysisId ? MOCK_RESULTS_DB.findIndex(r => r.id === analysisId) : 0
  const [mockIndex, setMockIndex] = useState(initialIndex >= 0 ? initialIndex : 0)

  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [loading, setLoading] = useState(true)
  const [error] = useState<string | null>(null)


  useEffect(() => {
    async function loadData() {
      if (import.meta.env.VITE_USE_MOCK_API === "true") {
        setResult(MOCK_RESULTS_DB[mockIndex])
        setLoading(false)
        return
      }

      if (!analysisId) {
        setResult(MOCK_RESULTS_DB[mockIndex])
        setLoading(false)
        return
      }

      try {
        setLoading(true)
        const res = await getAnalysisResult(analysisId)
        if (res) {
          setResult(res)
        } else {
          setResult(MOCK_RESULTS_DB[mockIndex])
        }
      } catch (err) {
        console.warn("API failed, falling back to mock", err)
        setResult(MOCK_RESULTS_DB[mockIndex])
      } finally {
        setLoading(false)
      }
    }
    loadData()
  }, [analysisId, mockIndex])

  if (loading) {
    return (
      <div className="w-full py-8 px-4 sm:px-6 lg:px-8">
        <div className="max-w-7xl mx-auto space-y-8 animate-pulse">
          <div className="h-16 bg-secondary rounded-2xl w-full" />
          <div className="h-48 bg-secondary rounded-[22px] w-full" />
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 w-full">
            <div className="h-96 bg-secondary rounded-[22px] w-full lg:col-span-8" />
            <div className="h-96 bg-secondary rounded-[22px] w-full lg:col-span-4" />
          </div>
        </div>
      </div>
    )
  }

  if (error || !result) {
    return (
      <div className="w-full py-8 px-4 sm:px-6 lg:px-8">
        <div className="max-w-7xl mx-auto">
          <PageHeader 
            category="Workspace"
            title="Analysis Results" 
            description="View detailed AI predictions, confidence metrics, and explainability visualizations."
            breadcrumbs={[
              { label: "New Analysis", href: "/analysis" },
              { label: "Results" }
            ]}
          />
          <EmptyResults />
        </div>
      </div>
    )
  }

  const isBrain = result.inputType === "Brain Image"
  const isVideo = result.inputType === "Cardiac Video"

  return (
    <motion.div 
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
      className="w-full py-6 md:py-10 px-4 sm:px-6 lg:px-8 max-w-full overflow-x-hidden"
    >
      <div className="max-w-7xl mx-auto space-y-8 w-full">
        {/* Top Navigation Bar */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => navigate("/analysis")}
              className="inline-flex items-center gap-2 text-xs font-semibold text-muted-foreground hover:text-foreground transition-colors"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              Back to Upload
            </button>

          </div>

          {(!analysisId || import.meta.env.VITE_USE_MOCK_API === "true") && (
            <div className="flex items-center gap-1.5 bg-card border border-border p-1 rounded-xl text-xs shadow-sm overflow-x-auto max-w-full">
              <span className="text-[11px] font-medium text-muted-foreground px-2 flex items-center gap-1 whitespace-nowrap">
                <RefreshCw className="w-3 h-3" /> Sample:
              </span>
              {MOCK_RESULTS_DB.map((m, i) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setMockIndex(i)}
                  className={`px-2.5 py-1 rounded-lg text-xs font-semibold transition-all whitespace-nowrap ${
                    mockIndex === i
                      ? "bg-primary text-primary-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  {m.inputType === "Brain Image" ? "Brain" : m.inputType === "Cardiac Video" ? "Video" : m.status === "uncertain" ? "Uncertain" : "Heart"}
                </button>
              ))}
            </div>
          )}
        </div>

        <ResultHeader result={result} />

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 w-full">
          {/* PRIMARY RESULT */}
          <div className="col-span-1 lg:col-span-12">
            {isVideo ? (
              <VideoAnalysisCard
                videoData={result.videoData}
                prediction={result.prediction}
                probability={result.probability}
              />
            ) : (
              <MainResultCard 
                result={result} 
                showProbabilityDistribution={settings.showProbabilityDistribution} 
              />
            )}
          </div>

          {/* MAIN VISUAL GRID: ~65% VIEWER (8 cols) & ~35% SUMMARY (4 cols) */}
          {!isVideo ? (
            <>
              <div className="col-span-1 lg:col-span-8 flex flex-col gap-6">
                <ImageViewer 
                  originalUrl={result.base64Image}
                  aiHighlightsUrl={result.base64GradCam}
                  cardiacRegionUrl={result.base64Overlay || result.base64Mask}
                  isBrain={isBrain}
                  defaultTab={settings.showAiHighlightsAutomatically ? "highlights" : "original"}
                />
              </div>

              <div className="col-span-1 lg:col-span-4 flex flex-col gap-6">
                <AnalysisSummaryCard result={result} />
              </div>
            </>
          ) : (
            <div className="col-span-1 lg:col-span-12">
              <AnalysisSummaryCard result={result} />
            </div>
          )}

          {/* EXPLAINABLE AI */}
          <div className="col-span-1 lg:col-span-12">
            <AiExplanationCard result={result} />
          </div>

          {/* TECHNICAL DETAILS */}
          {result.technicalDetails && (
            <div className="col-span-1 lg:col-span-12">
              <TechnicalDetails details={result.technicalDetails} />
            </div>
          )}
        </div>

        {/* Action Bar / Disclaimer */}
        <div className="pt-6 pb-2 border-t border-border flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-muted-foreground">
          <Button
            variant="outline"
            size="sm"
            onClick={() => navigate(`/report/${result.id}`)}
            className="h-8 rounded-md gap-2 w-full sm:w-auto font-medium"
          >
            <FileText className="w-3.5 h-3.5 text-muted-foreground" />
            Analysis Report
          </Button>

          <span>
            FetalSense AI is a research prototype. Its outputs are not clinically validated diagnoses.
          </span>
        </div>
      </div>
    </motion.div>
  )
}
