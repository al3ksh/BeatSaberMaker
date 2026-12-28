import React from "react";
import ReactDOM from "react-dom/client";
import { App } from "./App";
import "./index.css";

// A file dropped beside the drop area is not opened instead of the app.
for (const kind of ["dragover", "drop"]) window.addEventListener(kind, (e) => e.preventDefault());

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
