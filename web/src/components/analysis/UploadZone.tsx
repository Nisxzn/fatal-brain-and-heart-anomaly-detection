import { Upload, FileVideo, Image as ImageIcon } from "lucide-react"
import { Button } from "@/components/ui/button"
import { useState } from "react"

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
    <div className="flex flex-col items-center gap-6 w-full">
      {/* Upload area */}
      <div
        className={`w-full border-2 border-dashed rounded-xl transition-all duration-200 ${
          isDragging
            ? "border-foreground/50 bg-secondary/50 scale-[1.005]"
            : "border-border/90 bg-card hover:border-foreground/30 hover:bg-secondary/20 shadow-xs"
        }`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
      >
        <div className="flex flex-col items-center justify-center py-12 sm:py-14 px-6 text-center">
          <div className={`w-12 h-12 rounded-xl border flex items-center justify-center mb-4 transition-all ${
            isDragging ? "border-foreground/40 bg-foreground/10 text-foreground scale-105" : "border-border bg-secondary/40 text-muted-foreground"
          }`}>
            <Upload className="w-6 h-6 stroke-[1.75]" />
          </div>

          <p className="text-base sm:text-lg font-semibold text-foreground mb-1">
            {isDragging ? "Drop file to upload" : "Drag and drop your file"}
          </p>
          <p className="text-xs sm:text-sm text-muted-foreground mb-5">
            or click to browse from your device
          </p>

          <Button
            size="sm"
            variant="outline"
            className="rounded-lg h-9 sm:h-10 px-5 text-sm font-medium shadow-xs hover:bg-secondary hover:text-foreground transition-all cursor-pointer"
            onClick={() => document.getElementById("file-upload")?.click()}
          >
            Browse Files
          </Button>

          <input
            id="file-upload"
            type="file"
            className="hidden"
            accept="image/png, image/jpeg, image/jpg, video/mp4"
            onChange={handleFileInput}
          />

          <div className="mt-6 flex flex-wrap items-center justify-center gap-3 sm:gap-4 text-xs text-muted-foreground">
            <span className="flex items-center gap-1.5">
              <ImageIcon className="h-3.5 w-3.5" />
              PNG, JPG, JPEG
            </span>
            <span className="text-border">·</span>
            <span className="flex items-center gap-1.5">
              <FileVideo className="h-3.5 w-3.5" />
              MP4 Video
            </span>
            <span className="text-border">·</span>
            <span>Max 500 MB</span>
          </div>
        </div>
      </div>

      {/* Demo samples */}
      <div className="flex flex-wrap items-center justify-center gap-2 text-xs sm:text-[13px] text-muted-foreground">
        <span>Try with a sample:</span>
        <button
          type="button"
          onClick={() => onMockSelect("heart")}
          className="px-2.5 py-1 rounded-md border border-border bg-secondary/40 hover:bg-secondary text-foreground text-xs font-medium transition-colors cursor-pointer"
        >
          Cardiac image
        </button>
        <button
          type="button"
          onClick={() => onMockSelect("brain")}
          className="px-2.5 py-1 rounded-md border border-border bg-secondary/40 hover:bg-secondary text-foreground text-xs font-medium transition-colors cursor-pointer"
        >
          Brain image
        </button>
        <button
          type="button"
          onClick={() => onMockSelect("video")}
          className="px-2.5 py-1 rounded-md border border-border bg-secondary/40 hover:bg-secondary text-foreground text-xs font-medium transition-colors cursor-pointer"
        >
          Cardiac video
        </button>
      </div>
    </div>
  )
}
