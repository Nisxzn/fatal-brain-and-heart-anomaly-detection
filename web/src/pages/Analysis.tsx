import { useState } from "react"
import { useSearchParams } from "react-router-dom"
import { UploadZone } from "@/components/analysis/UploadZone"
import { FilePreview } from "@/components/analysis/FilePreview"
import { ProcessingState } from "@/components/analysis/ProcessingState"
import { ErrorState } from "@/components/analysis/ErrorState"
import { UncertainState } from "@/components/analysis/UncertainState"
import { motion, AnimatePresence } from "framer-motion"
import type { 
  AnalysisStatus, 
  AnalysisType, 
  UploadedFile, 
  PipelineStage
} from "@/lib/mock/analysis"
import { toast } from "sonner"
import { useNavigate } from "react-router-dom"
import { uploadForAnalysis } from "@/api/analysis"
import { useSettings } from "@/context/settings-context"

export function Analysis() {
  const [searchParams] = useSearchParams()
  const queryMode = searchParams.get("mode") as AnalysisType | null
  const { settings } = useSettings()

  const configuredDefaultMode: AnalysisType = queryMode || 
    (settings.defaultAnalysisMode === "heart" ? "heart" : settings.defaultAnalysisMode === "brain" ? "brain" : "unknown")

  const navigate = useNavigate()

  const [status, setStatus] = useState<AnalysisStatus>("idle")
  const [file, setFile] = useState<UploadedFile | null>(null)
  const [rawFile, setRawFile] = useState<File | null>(null)
  const [analysisType, setAnalysisType] = useState<AnalysisType>(configuredDefaultMode)
  const [pipeline, setPipeline] = useState<PipelineStage[]>([])
  const [currentStage, setCurrentStage] = useState(0)

  const handleFileSelect = (selectedFile: File) => {
    // Validate file type
    const validTypes = ["image/png", "image/jpeg", "image/jpg", "video/mp4"]
    if (!validTypes.includes(selectedFile.type)) {
      toast.error("Invalid file type. Please upload a PNG, JPG, or MP4.")
      return
    }

    // Validate size (500MB)
    if (selectedFile.size > 500 * 1024 * 1024) {
      toast.error("File is too large. Maximum size is 500MB.")
      return
    }

    const isVideo = selectedFile.type.startsWith("video")
    const determinedType: AnalysisType = isVideo ? "heart" : (configuredDefaultMode !== "unknown" ? configuredDefaultMode : "unknown")
    
    const fileObj: UploadedFile = {
      name: selectedFile.name,
      size: selectedFile.size,
      type: selectedFile.type.split("/")[1] || "unknown",
      url: URL.createObjectURL(selectedFile),
      isVideo
    }

    setRawFile(selectedFile)
    setFile(fileObj)
    setAnalysisType(determinedType)
    setStatus("uploaded")
    toast.success("File uploaded successfully")

    if (settings.autoStartAnalysis) {
      toast.info("Auto-starting analysis as enabled in Settings...")
      setTimeout(() => {
        executeAnalysis(selectedFile, determinedType)
      }, 350)
    }
  }


  const handleMockSelect = (type: "heart" | "brain" | "video") => {
    setFile({
      name: type === "video" ? "fetal_heart_4ch.mp4" : `fetal_${type}_scan.jpg`,
      size: type === "video" ? 14500000 : 2300000,
      type: type === "video" ? "mp4" : "jpeg",
      url: "",
      isVideo: type === "video"
    })
    setAnalysisType(type === "video" ? "heart" : type)
    setStatus("uploaded")
    toast.success(`Mock ${type} dataset loaded`)
  }

  const handleRemove = () => {
    setFile(null)
    setStatus("idle")
    setAnalysisType("unknown")
  }

  const executeAnalysis = async (targetFile?: File, targetType?: AnalysisType, mode?: "enhanced" | "research") => {
    const fileToUpload = targetFile || rawFile
    if (!fileToUpload && !import.meta.env.VITE_USE_MOCK_API) {
      toast.error("Please upload a file for analysis.")
      return
    }
    
    setStatus("processing")
    const p: PipelineStage[] = [
      { id: "s1", label: "Preparing", status: "completed" },
      { id: "s2", label: "Analyzing", status: "pending" },
      { id: "s3", label: "Finalizing", status: "pending" },
    ]
    setPipeline(p)
    setCurrentStage(1)

    let step = 1
    const interval = setInterval(() => {
      if (step < 2) {
        setCurrentStage(step)
        setPipeline(prev => prev.map((s, i) => {
          if (i < step) return { ...s, status: "completed" }
          if (i === step) return { ...s, status: "processing" }
          return s
        }))
        step++
      }
    }, 1500)

    try {
      let result;
      const currentType = targetType || analysisType
      if (fileToUpload) {
        const forceAnatomy = (currentType === "heart" || currentType === "brain") ? currentType : undefined
        result = await uploadForAnalysis(fileToUpload, forceAnatomy, mode)
      } else {
        const forceAnatomy = (currentType === "heart" || currentType === "brain") ? currentType : undefined
        result = await uploadForAnalysis(new File([], "mock"), forceAnatomy, mode)
      }
      
      clearInterval(interval)
      
      setPipeline(prev => prev.map(s => ({ ...s, status: "completed" })))
      setCurrentStage(3)
      
      setTimeout(() => {
        toast.success("Analysis completed")
        navigate(`/results/${result.analysisId}`)
      }, 800)
      
    } catch (err) {
      clearInterval(interval)
      setStatus("error")
      toast.error(err instanceof Error ? err.message : "Analysis failed")
    }
  }

  const handleAnalyze = (mode?: "enhanced" | "research") => {
    executeAnalysis(rawFile || undefined, analysisType, mode)
  }


  return (
    <div className="flex flex-col max-w-3xl mx-auto w-full py-2 sm:py-6 flex-1 justify-center">
      <div className="text-center mb-6 sm:mb-8 space-y-2">
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-foreground">
          Start a new analysis
        </h1>
        <p className="text-sm sm:text-base text-muted-foreground max-w-md mx-auto">
          Upload an ultrasound image or cardiac video to begin.
        </p>
      </div>

      <div className="w-full relative">
        <AnimatePresence mode="wait">
          {status === "idle" && (
            <motion.div
              key="idle"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.3 }}
            >
              <UploadZone onFileSelect={handleFileSelect} onMockSelect={handleMockSelect} />
            </motion.div>
          )}

          {status === "uploaded" && file && (
            <motion.div
              key="uploaded"
              initial={{ opacity: 0, scale: 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.98 }}
              transition={{ duration: 0.3 }}
            >
              <FilePreview file={file} onRemove={handleRemove} onAnalyze={handleAnalyze} />
            </motion.div>
          )}

          {status === "processing" && (
            <motion.div
              key="processing"
              initial={{ opacity: 0, scale: 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.98 }}
              transition={{ duration: 0.3 }}
            >
              <ProcessingState stages={pipeline} currentStageIndex={currentStage} />
            </motion.div>
          )}

          {status === "error" && (
            <motion.div
              key="error"
              initial={{ opacity: 0, scale: 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.98 }}
              transition={{ duration: 0.3 }}
            >
              <ErrorState onRetry={handleRemove} />
            </motion.div>
          )}

          {status === "uncertain" && (
            <motion.div
              key="uncertain"
              initial={{ opacity: 0, scale: 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.98 }}
              transition={{ duration: 0.3 }}
            >
              <UncertainState onRetry={handleRemove} onViewInput={() => {}} />
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  )
}
