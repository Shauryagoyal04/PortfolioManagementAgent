"use client";

export default function LoadingSpinner() {
  return (
    <div className="flex flex-col items-center justify-center min-h-[60vh] gap-4">
      <div className="w-12 h-12 border-4 border-blue-200 border-t-blue-600 rounded-full animate-spin" />
      <p className="text-lg text-gray-600">Analyzing portfolio...</p>
      <p className="text-sm text-gray-400">
        Running optimization, regime detection & backtesting
      </p>
    </div>
  );
}
