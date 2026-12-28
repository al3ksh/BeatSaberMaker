/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        bs: {
          bg: "#25232c",
          surface: "#1c1a22",
          border: "#3d3a47",
          red: "#e2454c",
          blue: "#3f9ce2",
        },
      },
    },
  },
  plugins: [],
};
