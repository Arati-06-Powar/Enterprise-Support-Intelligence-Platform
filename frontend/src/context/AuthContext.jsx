import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  fetchMe,
  getAuthToken,
  login as apiLogin,
  setAuthToken,
  setUnauthorizedHandler
} from "../services/api";

const AuthContext = createContext(null);

function readStoredUser() {
  if (typeof window === "undefined" || !window.sessionStorage) return null;
  try {
    const raw = window.sessionStorage.getItem("esip_user");
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function AuthProvider({ children }) {
  const navigate = useNavigate();
  const [user, setUser] = useState(readStoredUser);
  const [token, setTokenState] = useState(() => getAuthToken());
  const [checkingSession, setCheckingSession] = useState(() => Boolean(getAuthToken()));

  const logout = useCallback(
    (redirect = true) => {
      setAuthToken("");
      setTokenState("");
      setUser(null);
      if (typeof window !== "undefined" && window.sessionStorage) {
        window.sessionStorage.removeItem("esip_user");
      }
      if (redirect) {
        navigate("/login", { replace: true });
      }
    },
    [navigate]
  );

  useEffect(() => {
    setUnauthorizedHandler(() => logout(true));
    return () => setUnauthorizedHandler(null);
  }, [logout]);

  useEffect(() => {
    let active = true;
    const currentToken = getAuthToken();
    if (!currentToken) {
      setCheckingSession(false);
      return;
    }
    fetchMe()
      .then((profile) => {
        if (!active) return;
        setUser(profile);
        if (typeof window !== "undefined" && window.sessionStorage) {
          window.sessionStorage.setItem("esip_user", JSON.stringify(profile));
        }
      })
      .catch(() => {
        if (active) logout(false);
      })
      .finally(() => {
        if (active) setCheckingSession(false);
      });
    return () => {
      active = false;
    };
  }, [logout]);

  const signIn = useCallback(async (email, password) => {
    const res = await apiLogin(email, password);
    setAuthToken(res.access_token);
    setTokenState(res.access_token);
    setUser(res.user);
    if (typeof window !== "undefined" && window.sessionStorage) {
      window.sessionStorage.setItem("esip_user", JSON.stringify(res.user));
    }
    return res.user;
  }, []);

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        isAuthenticated: Boolean(token && user),
        checkingSession,
        signIn,
        logout
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return ctx;
}
