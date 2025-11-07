# Nazar Protocol - Tourist Safety & Monitoring System

A comprehensive full-stack application designed to enhance tourist safety through real-time monitoring, AI-powered assistance, and emergency alert systems. The system connects tourists with local law enforcement for seamless safety management.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Frontend Documentation](#frontend-readme)
- [Backend Documentation](#backend-readme)
- [Contributing](#contributing)
- [License](#license)

---

## 🌟 Overview

**Nazar Protocol** is a dual-dashboard system:
- **Tourist Dashboard**: Enables tourists (foreign & domestic) to share location, send SOS alerts, access AI chatbot assistance, and scan QR codes for safety verification
- **Police Dashboard**: Provides real-time monitoring of all registered tourists, location tracking via interactive maps, alert management, and emergency response coordination

---

## ✨ Features

### Tourist Features
- 🔐 Secure registration & login (Foreign/Domestic)
- 📍 Real-time GPS location sharing
- 🆘 Emergency SOS alert system
- 🤖 AI-powered travel assistant chatbot
- 📱 QR code scanning for safety verification
- 👥 Family member location tracking
- 🌐 Multi-language support ready
- 🔔 Receive safety alerts from authorities

### Police Features
- 🗺️ Live map visualization of all tourists
- 👁️ Real-time location monitoring
- 🚨 Receive and manage SOS alerts
- 📊 Tourist data analytics dashboard
- 🔍 Search and filter tourists
- 📢 Broadcast safety alerts to tourists
- 👮 Multi-officer authentication system
- 🌍 Mapbox integration for precise tracking

---

## 🛠️ Tech Stack

### Frontend
- **Framework**: React 18+ with Vite
- **Routing**: React Router v6
- **State Management**: React Hooks (useState, useEffect, useContext)
- **Styling**: Tailwind CSS
- **Maps**: Mapbox GL JS
- **Real-time**: Socket.IO Client
- **HTTP Client**: Axios
- **Animations**: Framer Motion
- **QR Code**: html5-qrcode
- **Icons**: React Icons

### Backend
- **Runtime**: Node.js (v20+)
- **Framework**: Express.js 5
- **Database**: MongoDB with Mongoose
- **Authentication**: JWT + bcrypt
- **Real-time**: Socket.IO
- **Validation**: express-validator
- **AI Integration**: Google Generative AI (Gemini)
- **QR Generation**: qrcode library
- **Security**: CORS, cookie-parser, helmet

---

## 📁 Project Structure

```
tempproject/
├── frontend/               # React frontend application
│   ├── src/
│   │   ├── tourist/       # Tourist dashboard components
│   │   │   ├── pages/     # Page components (Emergency, Alerts, etc.)
│   │   │   └── components/ # Reusable components (Navbar, QR Reader, etc.)
│   │   └── police_dashboard/ # Police dashboard components
│   │       ├── pages/     # Police pages (Nazar, TouristProfile, etc.)
│   │       └── components/ # Police components (ScreenshotProtector, etc.)
│   └── package.json
│
├── backend/               # Node.js backend services
│   ├── tourist_dashboard/ # Tourist API services
│   │   ├── models/       # Mongoose schemas
│   │   ├── routes/       # API routes
│   │   ├── controllers/  # Request handlers
│   │   ├── services/     # Business logic
│   │   ├── middlewares/  # Auth & validation
│   │   └── db/          # Database connection
│   │
│   ├── police_dashboard/ # Police API services
│   │   ├── models/      # Police & Alert schemas
│   │   ├── routes/      # Police routes
│   │   ├── controllers/ # Police controllers
│   │   └── services/    # Police services
│   │
│   ├── server.js        # Main server entry point
│   └── package.json
│
├── gemini.cli.js         # Gemini AI CLI tool (optional)
└── README.md            # This file
```

---

## 🚀 Installation

### Prerequisites
- Node.js (v20.0.0 or higher)
- MongoDB (v6.0 or higher)
- npm or yarn
- Mapbox account (for map features)
- Google AI API key (for chatbot)

### Clone Repository
```bash
git clone <repository-url>
cd tempproject
```

### Backend Setup
```bash
cd backend
npm install
```

### Frontend Setup
```bash
cd frontend
npm install
```

---

## ⚙️ Configuration

### Backend Environment Variables

Create `.env` file in `backend/` directory:

```env
# Server Configuration
POLICE_PORT=3000
TOURIST_PORT=4000
SOCKET_PORT=8080

# Database
MONGO_URI=mongodb://localhost:27017/nazar_protocol

# JWT Authentication
JWT_SECRET=your_super_secure_jwt_secret_key_here

# Google AI (Gemini)
GOOGLE_API_KEY=your_google_ai_api_key_here

# Environment
NODE_ENV=development
```

### Frontend Environment Variables

Create `.env` file in `frontend/` directory:

```env
VITE_MAPBOX_ACCESS_TOKEN=your_mapbox_token_here
VITE_POLICE_API_URL=http://localhost:3000
VITE_TOURIST_API_URL=http://localhost:4000
VITE_SOCKET_URL=http://localhost:8080
```

---

## 💻 Usage

### Start Backend Services

```bash
cd backend
npm start
```

This starts:
- Police API Server on `http://localhost:3000`
- Tourist API Server on `http://localhost:4000`
- Socket.IO Server on `http://localhost:8080`

### Start Frontend

```bash
cd frontend
npm run dev
```

Access the application at `http://localhost:5173`

### Development Mode

For hot-reload during development:

```bash
# Backend (using nodemon)
cd backend
npm run dev

# Frontend
cd frontend
npm run dev
```

---

## 📚 API Documentation

### Tourist API Endpoints

#### Authentication
```
POST /api/tourist/registerforeigntourist
POST /api/tourist/registerdomestictourist
POST /api/tourist/foreigntouristlogin
POST /api/tourist/domestictouristlogin
GET  /api/tourist/foreigntouristlogout
GET  /api/tourist/domestictouristlogout
```

#### Profile & Location
```
GET  /api/tourist/foreigntouristprofile
GET  /api/tourist/domestictouristprofile
POST /api/tourist/update-location
POST /api/tourist/find-member
GET  /api/tourist/profile
```

### Police API Endpoints

#### Authentication
```
POST /police/registerpolice
POST /police/policelogin
GET  /police/policelogout
GET  /police/policeprofile
```

#### Monitoring & Alerts
```
GET  /police/total-tourist
POST /police/alert
GET  /police/alert
POST /api/alerts/send
GET  /api/alerts/
```

### Socket.IO Events

```javascript
// Client → Server
socket.emit('ai-message', userMessage)

// Server → Client
socket.on('ai-message-response', aiResponse)
```

---

## 🎨 Frontend README

See detailed frontend documentation: [Frontend Documentation](./frontend/README.md)

### Key Frontend Features
- **Tourist Dashboard**: Real-time location sharing, SOS button, AI chatbot
- **Police Dashboard**: Live map with tourist markers, alert management, profile viewing
- **Responsive Design**: Mobile-first approach with Tailwind CSS
- **Protected Routes**: Authentication guards for secure access
- **Real-time Updates**: WebSocket integration for instant notifications

---

## 🔧 Backend README

See detailed backend documentation: [Backend Documentation](./backend/README.md)

### Key Backend Features
- **Dual Database Models**: Separate schemas for foreign & domestic tourists
- **JWT Authentication**: Secure token-based auth with HTTP-only cookies
- **GeoJSON Location Storage**: MongoDB geospatial queries for location data
- **AI Integration**: Google Gemini API for intelligent chatbot responses
- **Alert System**: Real-time alert creation and broadcasting
- **Multi-server Architecture**: Separate services for police and tourist operations

---

## 📖 Detailed Setup Guides

### MongoDB Setup

1. Install MongoDB:
```bash
# macOS
brew install mongodb-community

# Ubuntu
sudo apt install mongodb

# Windows - Download from mongodb.com
```

2. Start MongoDB:
```bash
# macOS/Linux
mongod --dbpath /path/to/data

# Windows
net start MongoDB
```

### Mapbox Setup

1. Create account at [mapbox.com](https://mapbox.com)
2. Generate access token
3. Add to frontend `.env` file

### Google AI (Gemini) Setup

1. Visit [ai.google.dev](https://ai.google.dev)
2. Generate API key
3. Add to backend `.env` file

---

## 🧪 Testing

```bash
# Run backend tests
cd backend
npm test

# Run frontend tests
cd frontend
npm test
```

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👥 Authors

- Development Team - *Initial work*

---

## 🙏 Acknowledgments

- Google Generative AI for chatbot capabilities
- Mapbox for mapping services
- MongoDB for database solutions
- Express.js community
- React community

---

## 📞 Support

For support, email support@nazarprotocol.com or open an issue in the repository.

---

## 🗺️ Roadmap

- [ ] Mobile app (React Native)
- [ ] Offline mode support
- [ ] Multi-language interface
- [ ] Advanced analytics dashboard
- [ ] Integration with local emergency services
- [ ] Voice-based SOS activation
- [ ] Facial recognition for tourist verification

---

**Built with ❤️ for Tourist Safety**
