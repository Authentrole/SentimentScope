import './Footer.css';

function Footer() {
  return (
    <footer className="footer">
      <div className="footer-country">India</div>
      <div className="footer-links">
        <div className="footer-left">
          <a href="#">Advertising</a>
          <a href="#">Business</a>
          <a href="#">How Search works</a>
        </div>
        <div className="footer-right">
          <a href="#">Privacy</a>
          <a href="#">Terms</a>
          <a href="#">Settings</a>
        </div>
      </div>
    </footer>
  );
}

export default Footer;
