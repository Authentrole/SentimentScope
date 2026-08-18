import { Link } from 'react-router-dom';
import './Header.css';

function Header() {
  return (
    <header className="header">
      <div className="header-left">
        {/* Instagram Official Logo */}
        <a
          href="https://instagram.com"
          target="_blank"
          rel="noopener noreferrer"
          title="Instagram"
          className="icon-link"
        >
          <svg width="24" height="24" viewBox="0 0 448 512">
            <defs>
              <radialGradient id="IG" cx="30%" cy="107%" r="150%" fx="10%" fy="94%">
                <stop offset="0%" stopColor="#fdf497"/>
                <stop offset="5%" stopColor="#fdf497"/>
                <stop offset="45%" stopColor="#fd5949"/>
                <stop offset="60%" stopColor="#d6249f"/>
                <stop offset="90%" stopColor="#285AEB"/>
              </radialGradient>
            </defs>
            <rect width="448" height="512" rx="100" fill="url(#IG)" />
            <path fill="#fff" d="M224.1 141c-63.6 0-114.9 51.3-114.9 114.9S160.5 370.8 224.1 370.8 339 319.5 339 255.9 287.7 141 224.1 141zm0 186.6c-39.6 0-71.7-32.1-71.7-71.7s32.1-71.7 71.7-71.7 71.7 32.1 71.7 71.7-32.1 71.7-71.7 71.7zm146.4-194.3c0 14.9-12.1 27-27 27s-27-12.1-27-27 12.1-27 27-27 27 12.1 27 27zm76.1 27.2c-1.7-35.3-9.9-66.7-36.1-92.9S388.3 9.7 353 8c-35.3-1.7-141.3-1.7-176.6 0-35.3 1.7-66.7 9.9-92.9 36.1S9.7 123.7 8 159c-1.7 35.3-1.7 141.3 0 176.6 1.7 35.3 9.9 66.7 36.1 92.9s57.6 34.4 92.9 36.1c35.3 1.7 141.3 1.7 176.6 0 35.3-1.7 66.7-9.9 92.9-36.1s34.4-57.6 36.1-92.9c1.7-35.3 1.7-141.3 0-176.6zM398.8 388c-7.8 19.6-22.9 34.7-42.5 42.5-29.4 11.7-99.2 9-132.3 9s-102.9 2.6-132.3-9c-19.6-7.8-34.7-22.9-42.5-42.5-11.7-29.4-9-99.2-9-132.3s-2.6-102.9 9-132.3c7.8-19.6 22.9-34.7 42.5-42.5 29.4-11.7 99.2-9 132.3-9s102.9-2.6 132.3 9c19.6 7.8 34.7 22.9 42.5 42.5 11.7 29.4 9 99.2 9 132.3s2.6 102.9-9 132.3z"/>
          </svg>
        </a>
        {/* X (Twitter) Official Logo */}
        <a
          href="https://x.com"
          target="_blank"
          rel="noopener noreferrer"
          title="X"
          className="icon-link"
        >
          <svg width="24" height="24" viewBox="0 0 1200 1227" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect width="1200" height="1227" rx="240" fill="#fff"/>
            <path d="M928.5 1020H772.5L600 763.5L427.5 1020H271.5L540 630L271.5 237H427.5L600 493.5L772.5 237H928.5L660 630L928.5 1020Z" fill="#000"/>
          </svg>
        </a>
        {/* Reddit Official Logo */}
        <a
          href="https://reddit.com"
          target="_blank"
          rel="noopener noreferrer"
          title="Reddit"
          className="icon-link"
        >
          <svg width="24" height="24" viewBox="0 0 512 512">
            <circle cx="256" cy="256" r="256" fill="#FF4500"/>
            <ellipse cx="256" cy="350" rx="120" ry="70" fill="#fff"/>
            <ellipse cx="176" cy="280" rx="32" ry="32" fill="#fff"/>
            <ellipse cx="336" cy="280" rx="32" ry="32" fill="#fff"/>
            <ellipse cx="176" cy="280" rx="12" ry="12" fill="#000"/>
            <ellipse cx="336" cy="280" rx="12" ry="12" fill="#000"/>
            <ellipse cx="256" cy="340" rx="60" ry="20" fill="#000"/>
            <circle cx="370" cy="142" r="24" fill="#fff"/>
            <circle cx="370" cy="142" r="16" fill="#FF4500"/>
            <rect x="256" y="120" width="12" height="80" rx="6" fill="#fff" transform="rotate(15 256 120)"/>
          </svg>
        </a>
      </div>
      <div className="header-right">
        {/* LinkedIn */}
        <a
          href="https://www.linkedin.com/in/retesh-karmakar-ab3051228/"
          target="_blank"
          rel="noopener noreferrer"
          title="LinkedIn"
          className="icon-link"
        >
          <svg width="24" height="24" viewBox="0 0 24 24" fill="#0A66C2">
            <path d="M20.447 20.452h-3.554v-5.569c0-1.327-.027-3.037-1.849-3.037-1.851 0-2.132 1.445-2.132 2.939v5.667H9.358V9h3.414v1.561h.049c.476-.899 1.637-1.849 3.369-1.849 3.602 0 4.267 2.368 4.267 5.455v6.285zM5.337 7.433c-1.144 0-2.069-.926-2.069-2.066 0-1.143.925-2.069 2.069-2.069 1.143 0 2.066.926 2.066 2.069 0 1.14-.923 2.066-2.066 2.066zm1.777 13.019H3.56V9h3.554v11.452zM22.225 0H1.771C.792 0 0 .771 0 1.723v20.549C0 23.229.792 24 1.771 24h20.451C23.2 24 24 23.229 24 22.271V1.723C24 .771 23.2 0 22.225 0z"/>
          </svg>
        </a>
        {/* GitHub */}
        <a
          href="https://github.com/Authentrole"
          target="_blank"
          rel="noopener noreferrer"
          title="GitHub"
          className="icon-link"
        >
          <svg width="24" height="24" viewBox="0 0 24 24" fill="#181717">
            <path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.387.6.113.82-.258.82-.577 0-.285-.01-1.04-.016-2.04-3.338.724-4.042-1.416-4.042-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.084-.729.084-.729 1.205.084 1.84 1.236 1.84 1.236 1.07 1.834 2.809 1.304 3.495.997.108-.776.419-1.305.762-1.605-2.665-.305-5.466-1.334-5.466-5.93 0-1.31.469-2.381 1.236-3.221-.124-.303-.535-1.523.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.289-1.553 3.295-1.23 3.295-1.23.653 1.653.242 2.873.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.804 5.624-5.476 5.921.43.371.823 1.102.823 2.222 0 1.606-.014 2.898-.014 3.293 0 .322.216.694.825.576C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12"/>
          </svg>
        </a>
        11
      </div>
    </header>
  );
}

export default Header;
