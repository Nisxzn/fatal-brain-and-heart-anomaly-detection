const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api"
const USE_MOCK_API = import.meta.env.VITE_USE_MOCK_API === "true"

export { API_BASE_URL, USE_MOCK_API }

export async function fetchApi(endpoint: string, options: RequestInit = {}) {
  const url = `${API_BASE_URL}${endpoint}`
  
  try {
    const response = await fetch(url, options)
    if (!response.ok) {
      let errorMessage = "Network response was not ok"
      try {
        const errorData = await response.json()
        if (errorData && errorData.detail) {
          errorMessage = errorData.detail
        }
      } catch (e) {
        // Not JSON
      }
      throw new Error(errorMessage)
    }
    return await response.json()
  } catch (error) {
    console.error(`API Fetch Error [${endpoint}]:`, error)
    throw error
  }
}
