import { Route, BrowserRouter as Router, Routes } from 'react-router-dom';
import './App.css';
import About from './components/About';
import Header from './components/Header';
import Info from './components/Info'; // <-- import the new Info page
import Main from './components/Main';

function App() {
  return (
    <Router>
      <div className="app">
        <Header />
        <Routes>
          <Route path="/" element={<Main />} />
          <Route path="/about" element={<About />} />
          <Route path="/info" element={<Info />} /> {/* <-- new route */}
        </Routes>
      </div>
    </Router>
  );
}

export default App;
