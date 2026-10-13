import { Upload, FileVideo, Image as ImageIcon, ArrowRight } from "lucide-react"
import { Button } from "@/components/ui/button"
import { useState } from "react"
import { motion } from "framer-motion"

interface UploadZoneProps {
  onFileSelect: (file: File) => void
  onMockSelect: (type: "heart" | "brain" | "video") => void
}

export function UploadZone({ onFileSelect, onMockSelect }: UploadZoneProps) {
  const [isDragging, setIsDragging] = useState(false)

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault()
    setIsDragging(true)
  }

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault()
    setIsDragging(false)
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setIsDragging(false)
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onFileSelect(e.dataTransfer.files[0])
    }
  }

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      onFileSelect(e.target.files[0])
    }
  }

  return (
    <div className="flex flex-col items-center">
      <motion.div 
        whileHover={{ scale: 1.01 }} 
        transition={{ duration: 0.2 }}
        className="w-full max-w-2xl"
      >
        <div 
          className={`relative overflow-hidden bg-card rounded-[24px] border ${
            isDragging ? "border-primary ring-4 ring-primary/10" : "border-border"
          } shadow-sm transition-all duration-300 hover:shadow-md`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          {/* Subtle hover glow */}
          <div className="absolute inset-0 opacity-0 hover:opacity-100 bg-[radial-gradient(ellipse_at_top,_var(--tw-gradient-stops))] from-primary/5 to-transparent transition-opacity duration-500 pointer-events-none" />
          
          <div className="flex flex-col items-center justify-center py-12 px-6 text-center relative z-10">
            <div className={`w-16 h-16 rounded-full flex items-center justify-center mb-4 transition-colors duration-300 ${
              isDragging ? "bg-primary/20 text-primary scale-110" : "bg-secondary text-secondary-foreground"
            }`}>
              <Upload className="w-8 h-8" />
            </div>
            
            <h3 className="text-2xl font-bold tracking-tight text-foreground mb-2">
              {isDragging ? "Drop to upload" : "Drop your file here"}
            </h3>
            
            <p className="text-muted-foreground mb-6 text-lg">
              or browse from your computer
            </p>
            
            <div className="flex flex-col sm:flex-row gap-4 items-center">
              <Button size="lg" className="rounded-xl h-12 px-8 shadow-sm transition-all hover:-translate-y-0.5" onClick={() => document.getElementById("file-upload")?.click()}>
                Browse Files <ArrowRight className="w-4 h-4 ml-2" />
              </Button>
              <input 
                id="file-upload" 
                type="file" 
                className="hidden" 
                accept="image/png, image/jpeg, image/jpg, video/mp4" 
                onChange={handleFileInput} 
              />
            </div>

            <div className="mt-10 flex flex-wrap justify-center gap-6 text-sm text-muted-foreground font-medium">
              <div className="flex items-center gap-2"><ImageIcon className="h-4 w-4" /> PNG, JPG, JPEG</div>
              <div className="flex items-center gap-2"><FileVideo className="h-4 w-4" /> MP4 Video</div>
            </div>
          </div>
        </div>
      </motion.div>

      <div className="mt-12 flex flex-col items-center gap-4">
        <div className="flex gap-4">
          <button onClick={() => onMockSelect("heart")} className="text-sm font-medium text-muted-foreground hover:text-foreground transition-colors">
            Try Cardiac Image
          </button>
          <span className="text-muted-foreground/30">•</span>
          <button onClick={() => onMockSelect("brain")} className="text-sm font-medium text-muted-foreground hover:text-foreground transition-colors">
            Try Brain Image
          </button>
          <span className="text-muted-foreground/30">•</span>
          <button onClick={() => onMockSelect("video")} className="text-sm font-medium text-muted-foreground hover:text-foreground transition-colors">
            Try Cardiac Video
          </button>
        </div>
      </div>
    </div>
  )
}
