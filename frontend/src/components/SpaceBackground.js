import { useEffect, useRef, useState } from 'react';

const PLANETS = [
  { name: "Mercury", color: "#b1b1b1", orbit: 110, size: 10, speed: 0.020, info: "Mercury: Smallest planet." },
  { name: "Venus",   color: "#e7c97b", orbit: 170, size: 18, speed: 0.020, info: "Venus: Hottest planet." },
  { name: "Earth",   color: "#3ec6ff", orbit: 240, size: 22, speed: 0.020, info: "Earth: Our home!" },
  { name: "Mars",    color: "#ff5e5e", orbit: 310, size: 16, speed: 0.020, info: "Mars: The red planet." },
  { name: "Jupiter", color: "#ffb347", orbit: 400, size: 34, speed: 0.020, info: "Jupiter: Largest planet." },
];

function randomNebulaColor() {
  const colors = [
    'rgba(128,0,255,0.15)', 'rgba(0,255,255,0.09)', 'rgba(255,0,128,0.12)',
    'rgba(255,255,0,0.07)', 'rgba(0,128,255,0.11)'
  ];
  return colors[Math.floor(Math.random() * colors.length)];
}

export default function SpaceBackground() {
  const canvasRef = useRef();
  const [hoveredPlanet, setHoveredPlanet] = useState(null);
  const [pausedPlanet, setPausedPlanet] = useState(null);
  const planetAngles = useRef({});
  const mouse = useRef({ x: window.innerWidth / 2, y: window.innerHeight / 2 });

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    let width = window.innerWidth;
    let height = window.innerHeight;
    let animationId;

    function resize() {
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = width;
      canvas.height = height;
    }
    resize();
    window.addEventListener('resize', resize);

    // Nebula clouds
    const nebulae = Array.from({ length: 3 }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      radius: 180 + Math.random() * 200,
      color: randomNebulaColor(),
      dx: (Math.random() - 0.5) * 0.08,
      dy: (Math.random() - 0.5) * 0.08,
    }));

    // Stars
    const stars = Array.from({ length: 180 }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      r: Math.random() * 1.7 + 0.3,
      baseAlpha: 0.5 + Math.random() * 0.5,
      twinkleSpeed: 1.5 + Math.random() * 1.5,
      color: Math.random() < 0.7 ? '#fff' : `hsl(${Math.random()*360},80%,80%)`
    }));

    // Shooting stars
    const shootingStars = [];

    // Initialize planet angles
    PLANETS.forEach((planet, idx) => {
      if (planetAngles.current[planet.name] === undefined) {
        planetAngles.current[planet.name] = idx;
      }
    });

    // Animation loop
    function animate(time) {
      ctx.clearRect(0, 0, width, height);

      // Parallax factor based on mouse position (-0.5 to 0.5)
      const px = (mouse.current.x / width) - 0.5;
      const py = (mouse.current.y / height) - 0.5;

      // Nebula clouds (parallax)
      nebulae.forEach(n => {
        ctx.beginPath();
        ctx.arc(
          n.x + px * 60,
          n.y + py * 60,
          n.radius,
          0, 2 * Math.PI
        );
        ctx.closePath();
        ctx.globalAlpha = 1;
        ctx.fillStyle = n.color;
        ctx.filter = 'blur(20px)';
        ctx.fill();
        ctx.filter = 'none';
        n.x += n.dx;
        n.y += n.dy;
        if (n.x < -n.radius) n.x = width + n.radius;
        if (n.x > width + n.radius) n.x = -n.radius;
        if (n.y < -n.radius) n.y = height + n.radius;
        if (n.y > height + n.radius) n.y = -n.radius;
      });

      // Sun: center left, pulsing and parallax
      const sunX = width * 0.22 + px * 40;
      const sunY = height * 0.25 + py * 40;
      const sunRadius = 62 + Math.sin(time/300) * 4;
      ctx.save();
      ctx.beginPath();
      ctx.arc(sunX, sunY, sunRadius, 0, 2 * Math.PI);
      ctx.closePath();
      const sunGradient = ctx.createRadialGradient(sunX, sunY, sunRadius * 0.3, sunX, sunY, sunRadius);
      sunGradient.addColorStop(0, '#fffbe0');
      sunGradient.addColorStop(0.4, '#ffe066');
      sunGradient.addColorStop(1, 'rgba(255,200,0,0.09)');
      ctx.fillStyle = sunGradient;
      ctx.shadowColor = '#ffe066';
      ctx.shadowBlur = 60 + Math.sin(time/300)*8;
      ctx.globalAlpha = 1;
      ctx.fill();
      ctx.shadowBlur = 0;
      ctx.restore();

      // Planets (orbits and parallax)
      let planetHit = null;
      PLANETS.forEach((planet, idx) => {
        // Orbit
        ctx.save();
        ctx.globalAlpha = 0.13;
        ctx.beginPath();
        ctx.ellipse(
          sunX, sunY,
          planet.orbit, planet.orbit * 0.98,
          0, 0, 2 * Math.PI
        );
        ctx.strokeStyle = planet.color;
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 8]);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.restore();

        // Update or freeze planet angle
        if (!pausedPlanet || pausedPlanet !== planet.name) {
          planetAngles.current[planet.name] += planet.speed;
        }
        const angle = planetAngles.current[planet.name];

        // Planet position (parallax)
        const pxPlanet = sunX + Math.cos(angle) * planet.orbit + px * 30;
        const pyPlanet = sunY + Math.sin(angle) * planet.orbit + py * 30;

        // Mouse hover detection
        const dist = Math.hypot(mouse.current.x - pxPlanet, mouse.current.y - pyPlanet);
        let isHovered = dist < planet.size + 10;

        // Planet
        ctx.save();
        ctx.beginPath();
        ctx.arc(pxPlanet, pyPlanet, isHovered ? planet.size + 7 : planet.size, 0, 2 * Math.PI);
        ctx.closePath();
        ctx.globalAlpha = 1;
        ctx.fillStyle = planet.color;
        ctx.shadowColor = isHovered ? "#fff" : planet.color;
        ctx.shadowBlur = isHovered ? 28 : 18;
        ctx.fill();

        // Planet shadow
        ctx.shadowBlur = 0;
        ctx.globalAlpha = 0.2;
        ctx.beginPath();
        ctx.arc(pxPlanet + planet.size * 0.6, pyPlanet + planet.size * 0.6, planet.size, 0, 2 * Math.PI);
        ctx.fillStyle = "#222";
        ctx.fill();
        ctx.restore();

        // For click detection
        planet._screenX = pxPlanet;
        planet._screenY = pyPlanet;

        if (isHovered) planetHit = planet;
      });

      // Stars (parallax)
      stars.forEach((star, i) => {
        let sx = star.x + px * 100 * (i / stars.length);
        let sy = star.y + py * 100 * (i / stars.length);
        let twinkle = Math.sin(performance.now()/600 * star.twinkleSpeed + i) * 0.3 + star.baseAlpha;
        ctx.beginPath();
        ctx.arc(sx, sy, star.r, 0, 2 * Math.PI);
        ctx.fillStyle = star.color;
        ctx.globalAlpha = Math.max(0, Math.min(1, twinkle));
        ctx.shadowColor = star.color;
        ctx.shadowBlur = 8 + 12 * star.r;
        ctx.fill();
        ctx.shadowBlur = 0;
      });

      // Shooting stars (parallax)
      if (Math.random() < 0.004) {
        shootingStars.push({
          x: Math.random() * width * 0.7 + px * 80,
          y: Math.random() * height * 0.5 + py * 80,
          len: 180 + Math.random() * 80,
          speed: 10 + Math.random() * 8,
          angle: Math.PI / 4 + (Math.random() - 0.5) * 0.2,
          alpha: 1,
        });
      }
      shootingStars.forEach((s, idx) => {
        ctx.save();
        ctx.globalAlpha = s.alpha;
        ctx.strokeStyle = '#fff';
        ctx.shadowColor = '#fff';
        ctx.shadowBlur = 16;
        ctx.beginPath();
        ctx.moveTo(s.x, s.y);
        ctx.lineTo(s.x - Math.cos(s.angle) * s.len, s.y - Math.sin(s.angle) * s.len);
        ctx.lineWidth = 2.5;
        ctx.stroke();
        ctx.restore();

        s.x += Math.cos(s.angle) * s.speed;
        s.y += Math.sin(s.angle) * s.speed;
        s.alpha -= 0.012;
        if (s.alpha <= 0) shootingStars.splice(idx, 1);
      });

      // Show planet info tooltip
      if (planetHit) {
        ctx.save();
        ctx.globalAlpha = 1;
        ctx.font = "bold 18px Arial";
        ctx.fillStyle = "#fff";
        ctx.shadowColor = "#000";
        ctx.shadowBlur = 8;
        ctx.textAlign = "center";
        ctx.fillText(planetHit.info, width / 2, height * 0.12);
        ctx.restore();
        setHoveredPlanet(planetHit.name);
      } else {
        setHoveredPlanet(null);
      }

      ctx.globalAlpha = 1;
      animationId = requestAnimationFrame(animate);
    }
    animate(0);

    // Mouse movement: get position relative to canvas
    function handleMouseMove(e) {
      const rect = canvas.getBoundingClientRect();
      mouse.current.x = (e.clientX - rect.left) * (canvas.width / rect.width);
      mouse.current.y = (e.clientY - rect.top) * (canvas.height / rect.height);
    }
    canvas.addEventListener('mousemove', handleMouseMove);

    // Planet click detection
    function handleClick(e) {
      const rect = canvas.getBoundingClientRect();
      const mx = (e.clientX - rect.left) * (canvas.width / rect.width);
      const my = (e.clientY - rect.top) * (canvas.height / rect.height);
      for (const planet of PLANETS) {
        if (
          planet._screenX !== undefined &&
          Math.hypot(mx - planet._screenX, my - planet._screenY) < planet.size + 10
        ) {
          setPausedPlanet(planet.name === pausedPlanet ? null : planet.name);
          break;
        }
      }
    }
    canvas.addEventListener('click', handleClick);

    return () => {
      window.removeEventListener('resize', resize);
      canvas.removeEventListener('mousemove', handleMouseMove);
      canvas.removeEventListener('click', handleClick);
      cancelAnimationFrame(animationId);
    };
  }, [pausedPlanet]);

  return (
    <canvas
      ref={canvasRef}
      style={{
        position: 'fixed',
        inset: 0,
        width: '100vw',
        height: '100vh',
        zIndex: 0,
        pointerEvents: 'auto',
        background: 'black',
        transition: 'opacity 0.5s'
      }}
      aria-hidden="true"
    />
  );
}
