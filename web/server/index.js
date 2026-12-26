// Start the backend:  npm start   (from the web folder)
import { createApp } from "./app.js";

const PORT = Number(process.env.PORT ?? 3001);
createApp().listen(PORT, () => {
  console.log(`Energy Forecast Agent backend on http://localhost:${PORT}`);
});
