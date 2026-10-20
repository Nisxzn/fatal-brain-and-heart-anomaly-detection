import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs"
import { Sparkles, Image as ImageIcon, Layers, Plus, Minus, RotateCcw } from "lucide-react"
import { TransformWrapper, TransformComponent } from "react-zoom-pan-pinch"

interface ImageViewerProps {
  originalUrl?: string
  aiHighlightsUrl?: string
  cardiacRegionUrl?: string
  isBrain?: boolean
  defaultTab?: "original" | "highlights" | "cardiac"
}

export function ImageViewer({ originalUrl, aiHighlightsUrl, cardiacRegionUrl, isBrain, defaultTab = "original" }: ImageViewerProps) {
  const initialTab = (defaultTab === "highlights" && aiHighlightsUrl) ? "highlights" : "original"

  const renderZoomableImage = (url: string | undefined, altText: string, fallbackIcon: React.ReactNode, fallbackText: string) => {
    if (!url) {
      return (
        <div className="w-full h-[420px] md:h-[500px] bg-black rounded-md border border-border overflow-hidden flex flex-col items-center justify-center text-muted-foreground gap-2">
          {fallbackIcon}
          <span className="text-xs text-muted-foreground">{fallbackText}</span>
        </div>
      )
    }

    return (
      <div className="w-full h-[420px] md:h-[500px] bg-black rounded-md border border-border overflow-hidden flex items-center justify-center relative group">
        <TransformWrapper
          initialScale={1}
          minScale={0.5}
          maxScale={6}
          centerOnInit={true}
          wheel={{ step: 0.1 }}
        >
          {({ zoomIn, zoomOut, resetTransform }) => (
            <>
              {/* Subtle hover controls */}
              <div className="absolute top-3 right-3 z-20 flex items-center gap-1 bg-black/80 backdrop-blur-xs p-1 rounded-md opacity-0 group-hover:opacity-100 transition-opacity border border-white/10">
                <button
                  type="button"
                  onClick={() => zoomOut()}
                  className="p-1 hover:bg-white/15 rounded text-white/80 hover:text-white transition-colors"
                  title="Zoom Out"
                >
                  <Minus className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => zoomIn()}
                  className="p-1 hover:bg-white/15 rounded text-white/80 hover:text-white transition-colors"
                  title="Zoom In"
                >
                  <Plus className="w-3.5 h-3.5" />
                </button>
                <div className="w-[1px] h-3 bg-white/20 mx-0.5" />
                <button
                  type="button"
                  onClick={() => resetTransform()}
                  className="p-1 hover:bg-white/15 rounded text-white/80 hover:text-white transition-colors"
                  title="Reset Zoom"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                </button>
              </div>

              <TransformComponent 
                wrapperStyle={{ width: "100%", height: "100%" }}
                contentStyle={{ width: "100%", height: "100%", display: "flex", alignItems: "center", justifyContent: "center" }}
                wrapperClass="cursor-grab active:cursor-grabbing"
              >
                <img 
                  src={url} 
                  alt={altText} 
                  draggable={false}
                  className="max-h-full max-w-full object-contain block pointer-events-none select-none" 
                />
              </TransformComponent>
            </>
          )}
        </TransformWrapper>
      </div>
    )
  }

  return (
    <div className="w-full bg-card border border-border rounded-lg p-5">
      <Tabs defaultValue={initialTab} className="w-full">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-3.5 border-b border-border gap-3 mb-4">
          <div>
            <h2 className="text-sm font-semibold tracking-tight text-foreground">
              Ultrasound Viewer
            </h2>
          </div>
          <TabsList className="bg-secondary/60 rounded-md p-0.5 h-auto border border-border">
            <TabsTrigger 
              value="original" 
              className="px-2.5 py-1 rounded text-xs font-medium data-[state=active]:bg-background data-[state=active]:text-foreground data-[state=active]:shadow-xs transition-colors"
            >
              <div className="flex items-center gap-1.5">
                <ImageIcon className="w-3.5 h-3.5" />
                Original
              </div>
            </TabsTrigger>
            <TabsTrigger 
              value="highlights" 
              className="px-2.5 py-1 rounded text-xs font-medium data-[state=active]:bg-background data-[state=active]:text-foreground data-[state=active]:shadow-xs transition-colors"
            >
              <div className="flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5" />
                AI Highlights
              </div>
            </TabsTrigger>
            {!isBrain && (
              <TabsTrigger 
                value="cardiac" 
                className="px-2.5 py-1 rounded text-xs font-medium data-[state=active]:bg-background data-[state=active]:text-foreground data-[state=active]:shadow-xs transition-colors"
              >
                <div className="flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5" />
                  Cardiac Region
                </div>
              </TabsTrigger>
            )}
          </TabsList>
        </div>

        <TabsContent value="original" className="mt-0">
          {renderZoomableImage(originalUrl, "Original Ultrasound", <ImageIcon className="w-8 h-8 opacity-20" />, "Original image not available")}
        </TabsContent>

        <TabsContent value="highlights" className="mt-0">
          {renderZoomableImage(aiHighlightsUrl, "AI Highlights", <Sparkles className="w-8 h-8 opacity-20" />, "AI Highlights not available")}
        </TabsContent>

        {!isBrain && (
          <TabsContent value="cardiac" className="mt-0">
            {renderZoomableImage(cardiacRegionUrl, "Cardiac Region", <Layers className="w-8 h-8 opacity-20" />, "Cardiac Region not available")}
          </TabsContent>
        )}
      </Tabs>
    </div>
  )
}
