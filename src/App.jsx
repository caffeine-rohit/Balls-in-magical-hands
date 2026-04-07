import React, { useEffect, useRef, useState } from 'react';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import './index.css';

const App = () => {
  const [status, setStatus] = useState('Loading Camera & AI Models...');
  const canvasRef = useRef(null);
  const videoRef = useRef(null);

  // Core setup variables
  const NUM_PARTICLES = 400;
  const requestRef = useRef();

  useEffect(() => {
    let handLandmarker = null;
    let cameraStream = null;
    let particles = [];
    let canvasCtx = null;
    let runningMode = "VIDEO";
    let lastVideoTime = -1;

    // Smoothed hand data for LERP
    let smoothedHand = {
      wrist: { x: window.innerWidth / 2, y: window.innerHeight / 2 },
      meanFingertip: { x: 0, y: 0 },
      indexTip: { x: 0, y: 0, active: false },
      fistState: 'normal', // 'normal', 'closed', 'open'
      active: false
    };

    // Initialize Camera and MediaPipe Hands
    const initTracking = async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ 
            video: { width: 1280, height: 720, facingMode: "user" } 
        });
        cameraStream = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.onloadedmetadata = () => {
            videoRef.current.play();
          };
        }

        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.9/wasm"
        );
        
        handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
            delegate: "GPU"
          },
          runningMode: runningMode,
          numHands: 1
        });
        
        setStatus('');
        initCanvas();
      } catch (err) {
        console.error("Camera or tracking init error", err);
        setStatus("Error: Check camera permissions.");
      }
    };

    const initCanvas = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
      canvasCtx = canvas.getContext('2d');

      // Add dynamic 400 particles
      for (let i = 0; i < NUM_PARTICLES; i++) {
        const radFraction = Math.sqrt(Math.random()); // Evenly distributed area
        const theta = Math.random() * Math.PI * 2;
        particles.push({
          x: Math.random() * canvas.width,
          y: Math.random() * canvas.height,
          vx: (Math.random() - 0.5) * 2,
          vy: (Math.random() - 0.5) * 2,
          radius: 3 + Math.random() * 4, // Premium sphere size
          baseRadiusFraction: radFraction,
          baseTheta: theta,
          wanderAngle: Math.random() * Math.PI * 2
        });
      }

      window.addEventListener('resize', handleResize);
      startAnimation();
    };

    const handleResize = () => {
      if (canvasRef.current) {
        // Keeps particle layout properly bounded
        canvasRef.current.width = window.innerWidth;
        canvasRef.current.height = window.innerHeight;
      }
    };

    const startAnimation = () => {
      const loop = () => {
        const canvas = canvasRef.current;
        const video = videoRef.current;
        if (!canvas || !video) return;

        // --- 1. Hand Tracking Update ---
        if (handLandmarker && video.readyState >= 2) {
          if (video.currentTime !== lastVideoTime) {
            lastVideoTime = video.currentTime;
            
            const detections = handLandmarker.detectForVideo(video, performance.now());
            
            if (detections.landmarks && detections.landmarks.length > 0) {
              const landmarks = detections.landmarks[0];
              // Getting landmarks: 0 (wrist), 8 (index tip), 12, 16, 20
              const wrist = landmarks[0];
              const indexTip = landmarks[8];
              const middleTip = landmarks[12];
              const ringTip = landmarks[16];
              const pinkyTip = landmarks[20];
              
              // Mirror X for a natural tracking experience feel
              const mapX = (x) => canvas.width * (1 - x); 
              const mapY = (y) => canvas.height * y;

              const tWrist = { x: mapX(wrist.x), y: mapY(wrist.y) };
              const tIndex = { x: mapX(indexTip.x), y: mapY(indexTip.y) };
              const tMiddle = { x: mapX(middleTip.x), y: mapY(middleTip.y) };
              const tRing = { x: mapX(ringTip.x), y: mapY(ringTip.y) };
              const tPinky = { x: mapX(pinkyTip.x), y: mapY(pinkyTip.y) };

              // Calculate distance to evaluate fist contract vs relax
              const meanTipX = (tIndex.x + tMiddle.x + tRing.x + tPinky.x) / 4;
              const meanTipY = (tIndex.y + tMiddle.y + tRing.y + tPinky.y) / 4;

              const dx = meanTipX - tWrist.x;
              const dy = meanTipY - tWrist.y;
              const dist = Math.sqrt(dx * dx + dy * dy);
              
              // Scale size
              const scaleFactor = Math.min(canvas.width, canvas.height);
              const normalizedDist = dist / scaleFactor;

              let targetState = 'normal';
              if (normalizedDist < 0.12) targetState = 'closed'; // fist contracted
              else if (normalizedDist > 0.3) targetState = 'open'; // hand spread out heavily

              // Moderate Lerp physics integration for smooth but accurate exact hand mapping
              smoothedHand.wrist.x += (tWrist.x - smoothedHand.wrist.x) * 0.45;
              smoothedHand.wrist.y += (tWrist.y - smoothedHand.wrist.y) * 0.45;
              smoothedHand.indexTip.x += (tIndex.x - smoothedHand.indexTip.x) * 0.45;
              smoothedHand.indexTip.y += (tIndex.y - smoothedHand.indexTip.y) * 0.45;
              
              smoothedHand.active = true;
              smoothedHand.indexTip.active = true;
              smoothedHand.fistState = targetState;
            } else {
              smoothedHand.active = false;
              smoothedHand.indexTip.active = false;
              smoothedHand.fistState = 'normal';
            }
          }
        }

        // --- 2. Canvas Refresh ---
        canvasCtx.globalCompositeOperation = "source-over";
        // Subtle transparency creates fluid smooth trailing effect
        canvasCtx.fillStyle = 'rgba(10, 10, 10, 0.25)'; // Dark charcoal cleanup
        canvasCtx.fillRect(0, 0, canvas.width, canvas.height);

        // Switch to additive blending for neon premium glow effect
        canvasCtx.globalCompositeOperation = "lighter";

        // Optional anchor defaults to canvas center, tracks wrist if hand is present!
        const anchorX = smoothedHand.active ? smoothedHand.wrist.x : canvas.width / 2;
        const anchorY = smoothedHand.active ? smoothedHand.wrist.y : canvas.height / 2;

        // Revert to Pure White big aesthetic
        canvasCtx.globalCompositeOperation = "lighter";
        canvasCtx.fillStyle = '#ffffff'; 
        canvasCtx.shadowBlur = 0; 
        canvasCtx.beginPath(); 

        const maxD = Math.min(canvas.width, canvas.height);
        let currentScale = 0.25; // 50% screen size initial state (radius = 0.25)
        let gravityStr = 0.03; // Smooth, softer gravity to prevent aggressive bouncing

        if (smoothedHand.fistState === 'closed') {
           currentScale = 0.05; // Dense tight core
           gravityStr = 0.08; 
        } else if (smoothedHand.fistState === 'open') {
           currentScale = 0.45; // 90% screen size (almost the whole screen)
           gravityStr = 0.05;
        }

        const clusterRadius = maxD * currentScale;

        // --- 3. Custom Steering & Spring Physics Updates ---
        for (let i = 0; i < particles.length; i++) {
          let p = particles[i];
          
          let forceX = 0;
          let forceY = 0;

          // Slowly orbit around the center (adds alive rotation instead of chaotic noise)
          p.baseTheta += 0.0015 + (0.001 / (p.baseRadiusFraction + 0.1));

          // Each particle targets its specific coordinate in the "big ball" shape
          let targetX = anchorX + Math.cos(p.baseTheta) * (p.baseRadiusFraction * clusterRadius);
          let targetY = anchorY + Math.sin(p.baseTheta) * (p.baseRadiusFraction * clusterRadius);

          // Spring forces
          forceX += (targetX - p.x) * gravityStr;
          forceY += (targetY - p.y) * gravityStr;

          // Finger Distortion Mechanic (apply repulsor field over index tip)
          if (smoothedHand.indexTip.active) {
            const idxDx = p.x - smoothedHand.indexTip.x;
            const idxDy = p.y - smoothedHand.indexTip.y;
            const idxDistSq = idxDx * idxDx + idxDy * idxDy;
            const repRadiusSq = 180 * 180;

            if (idxDistSq < repRadiusSq && idxDistSq > 0) {
              const idxDist = Math.sqrt(idxDistSq);
              const repelForce = (1 - idxDist / 180) * 4.0; // intense carving power 
              forceX += (idxDx / idxDist) * repelForce;
              forceY += (idxDy / idxDist) * repelForce;
            }
          }

          // Speed update
          p.vx += forceX;
          p.vy += forceY;
          
          // Smoother, stable friction stops aggressive zipping
          p.vx *= 0.88;
          p.vy *= 0.88;

          p.x += p.vx;
          p.y += p.vy;

          // Batched Rendering points for peak smoothness
          canvasCtx.moveTo(p.x + p.radius, p.y);
          canvasCtx.arc(p.x, p.y, p.radius, 0, Math.PI * 2);
        }

        canvasCtx.fill(); // Run the batch fill once

        requestRef.current = requestAnimationFrame(loop);
      };
      
      requestRef.current = requestAnimationFrame(loop);
    };

    initTracking();

    return () => {
      window.removeEventListener('resize', handleResize);
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
      if (cameraStream) cameraStream.getTracks().forEach(t => t.stop());
      if (handLandmarker) handLandmarker.close();
    };
  }, []);

  return (
    <div style={{ position: 'relative', width: '100vw', height: '100vh', backgroundColor: '#0a0a0a', overflow: 'hidden' }}>
      <div style={{
        position: 'absolute', top: '24px', left: '28px', zIndex: 10,
        color: 'rgba(255, 255, 255, 0.9)', fontFamily: 'Inter, sans-serif', fontSize: '18px',
        fontWeight: '600', letterSpacing: '0.5px', pointerEvents: 'none'
      }}>
        Rohit.dev
      </div>
      {status && (
        <div style={{
          position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%, -50%)',
          color: 'rgba(255, 255, 255, 0.9)', fontFamily: 'sans-serif', fontSize: '20px', zIndex: 10, letterSpacing: '1px'
        }}>
          {status}
        </div>
      )}
      <video 
        ref={videoRef} 
        style={{ display: 'none' }} 
        playsInline 
      />
      <canvas 
        ref={canvasRef} 
        style={{ display: 'block', width: '100%', height: '100%' }}
      />
    </div>
  );
};

export default App;
