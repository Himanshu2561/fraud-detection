package main

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/go-redis/redis/v8"
)

// --- Models ---

type Transaction struct {
	TransactionID   string    `json:"transaction_id"`
	CustomerID      string    `json:"customer_id"`
	ROCode          string    `json:"RO_code"`
	Timestamp       time.Time `json:"timestamp"`
	TransactionType string    `json:"transaction_type"` // Sale, Recharge, Petromiles_Accrual, Petromiles_Redemption
	Amount          float64   `json:"amount"`
	IPAddress       string    `json:"ip_address"`
	DeviceID        string    `json:"device_id"`
	FuelType        string    `json:"fuel_type,omitempty"`
	PumpNumber      float64   `json:"pump_number,omitempty"`
	MilesEarned     float64   `json:"miles_earned,omitempty"`
	MilesRedeemed   float64   `json:"miles_redeemed,omitempty"`
	StreamEventType string    `json:"stream_event_type"`
	Latitude        float64   `json:"latitude,omitempty"`
	Longitude       float64   `json:"longitude,omitempty"`
}

type Rule struct {
	RuleID         string  `json:"rule_id"`
	RuleName       string  `json:"rule_name"`
	RuleType       string  `json:"rule_type"` // threshold, frequency, geo, duplicate
	Entity         string  `json:"entity"`    // Recharge, Sale, Petromiles_Redemption
	Condition      string  `json:"condition"` // e.g., "amount > 10000"
	ThresholdValue float64 `json:"threshold_value"`
	TimeWindow     string  `json:"time_window"` // e.g., "5m", "10m"
	Severity       string  `json:"severity"`
	Enabled        bool    `json:"enabled"`
}

type Alert struct {
	AlertID         string    `json:"alert_id"`
	RuleID          string    `json:"rule_id"`
	CustomerID      string    `json:"customer_id"`
	TransactionID   string    `json:"transaction_id"`
	RuleTriggered   string    `json:"rule_triggered"`
	Severity        string    `json:"severity"`
	Timestamp       time.Time `json:"timestamp"`
	ConfidenceScore float64   `json:"confidence_score"`
	Status          string    `json:"status"`
}

// --- Rule Engine ---

type RuleEngine struct {
	Rules       []Rule
	RedisClient *redis.Client
	ctx         context.Context
	// In-memory cache for demo purposes if Redis is unavailable
	lastLocation sync.Map // customer_id -> {lat, lon, timestamp}
}

type LocationInfo struct {
	Lat       float64
	Lon       float64
	Timestamp time.Time
}

func NewRuleEngine(rules []Rule, rdb *redis.Client) *RuleEngine {
	return &RuleEngine{
		Rules:       rules,
		RedisClient: rdb,
		ctx:         context.Background(),
	}
}

func (re *RuleEngine) Evaluate(tx Transaction) []Alert {
	var alerts []Alert
	for _, rule := range re.Rules {
		if !rule.Enabled {
			continue
		}

		// Filter by Entity if applicable
		if rule.Entity != "" && !strings.EqualFold(rule.Entity, tx.StreamEventType) {
			continue
		}

		triggered := false
		switch rule.RuleType {
		case "threshold":
			triggered = re.checkThreshold(rule, tx)
		case "frequency":
			triggered = re.checkFrequency(rule, tx)
		case "geo":
			triggered = re.checkGeo(rule, tx)
		case "duplicate":
			triggered = re.checkDuplicate(rule, tx)
		}

		if triggered {
			alerts = append(alerts, Alert{
				AlertID:       fmt.Sprintf("ALT-%d", time.Now().UnixNano()),
				RuleID:        rule.RuleID,
				CustomerID:    tx.CustomerID,
				TransactionID: tx.TransactionID,
				RuleTriggered: rule.RuleName,
				Severity:      rule.Severity,
				Timestamp:     time.Now(),
				Status:        "flagged",
			})
		}
	}
	return alerts
}

func (re *RuleEngine) checkThreshold(rule Rule, tx Transaction) bool {
	// Simple threshold check
	val := tx.Amount
	if tx.StreamEventType == "Petromiles_Redemption" {
		val = float64(tx.MilesRedeemed)
	}
	return val > rule.ThresholdValue
}

func (re *RuleEngine) checkFrequency(rule Rule, tx Transaction) bool {
	if re.RedisClient == nil {
		return false
	}

	window, _ := time.ParseDuration(rule.TimeWindow)
	key := fmt.Sprintf("freq:%s:%s", rule.RuleID, tx.CustomerID)

	// Use Redis ZSET for sliding window
	now := tx.Timestamp.Unix()
	re.RedisClient.ZAdd(re.ctx, key, &redis.Z{Score: float64(now), Member: tx.TransactionID})
	re.RedisClient.ZRemRangeByScore(re.ctx, key, "-inf", fmt.Sprintf("%d", now-int64(window.Seconds())))

	count, _ := re.RedisClient.ZCard(re.ctx, key).Result()

	return float64(count) > rule.ThresholdValue
}

func (re *RuleEngine) checkGeo(rule Rule, tx Transaction) bool {
	// Needs lat/lon from RO Master usually, let's assume tx has it for now
	if tx.Latitude == 0 && tx.Longitude == 0 {
		return false
	}

	val, ok := re.lastLocation.Load(tx.CustomerID)
	if !ok {
		re.lastLocation.Store(tx.CustomerID, LocationInfo{Lat: tx.Latitude, Lon: tx.Longitude, Timestamp: tx.Timestamp})
		return false
	}

	prev := val.(LocationInfo)
	dist := haversine(prev.Lat, prev.Lon, tx.Latitude, tx.Longitude)
	timeDiff := tx.Timestamp.Sub(prev.Timestamp).Hours()

	if timeDiff <= 0 {
		return false
	}

	speed := dist / timeDiff // km/h

	// Update last location
	re.lastLocation.Store(tx.CustomerID, LocationInfo{Lat: tx.Latitude, Lon: tx.Longitude, Timestamp: tx.Timestamp})

	return speed > rule.ThresholdValue // threshold_value = max allowed speed (e.g., 800 km/h)
}

func (re *RuleEngine) checkDuplicate(rule Rule, tx Transaction) bool {
	if re.RedisClient == nil {
		return false
	}

	// Fingerprint: customer_id + amount + RO_code (simplified)
	fingerprint := fmt.Sprintf("%s:%f:%s", tx.CustomerID, tx.Amount, tx.ROCode)
	key := fmt.Sprintf("dup:%s", fingerprint)

	// Check if exists in the last 5 minutes
	exists, _ := re.RedisClient.Exists(re.ctx, key).Result()
	if exists > 0 {
		return true
	}

	re.RedisClient.Set(re.ctx, key, "1", 5*time.Minute)
	return false
}

// --- Helpers ---

func haversine(lat1, lon1, lat2, lon2 float64) float64 {
	const R = 6371 // Earth radius in km
	dLat := (lat2 - lat1) * (math.Pi / 180)
	dLon := (lon2 - lon1) * (math.Pi / 180)
	a := math.Sin(dLat/2)*math.Sin(dLat/2) +
		math.Cos(lat1*(math.Pi/180))*math.Cos(lat2*(math.Pi/180))*
			math.Sin(dLon/2)*math.Sin(dLon/2)
	c := 2 * math.Atan2(math.Sqrt(a), math.Sqrt(1-a))
	return R * c
}

// --- Main ---

func main() {
	// Initialize Redis (optional, falls back to minimal functionality or errors if strictly required)
	rdb := redis.NewClient(&redis.Options{
		Addr: "localhost:6379",
	})

	// Sample Rules
	rules := []Rule{
		{
			RuleID:         "R001",
			RuleName:       "High Recharge Amount",
			RuleType:       "threshold",
			Entity:         "Recharge",
			ThresholdValue: 10000,
			Severity:       "high",
			Enabled:        true,
		},
		{
			RuleID:         "R002",
			RuleName:       "Rapid Transactions",
			RuleType:       "frequency",
			Entity:         "Recharge",
			ThresholdValue: 3,
			TimeWindow:     "5m",
			Severity:       "high",
			Enabled:        true,
		},
		{
			RuleID:         "R003",
			RuleName:       "Impossible Travel",
			RuleType:       "geo",
			ThresholdValue: 500, // 500 km/h
			Severity:       "high",
			Enabled:        true,
		},
	}

	engine := NewRuleEngine(rules, rdb)

	r := gin.Default()

	r.POST("/api/v1/ingest", func(c *gin.Context) {
		var tx Transaction
		if err := c.ShouldBindJSON(&tx); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}

		// Handle manual timestamp parsing if needed (JSON unmarshal might fail on some formats)
		// For simplicity, assuming ISO8601 works with default unmarshaler or pre-processed

		alerts := engine.Evaluate(tx)

		if len(alerts) > 0 {
			fmt.Printf("🚨 Alerts for TX %s: %+v\n", tx.TransactionID, alerts)
			c.JSON(http.StatusAccepted, gin.H{
				"status": "flagged",
				"alerts": alerts,
			})
		} else {
			c.JSON(http.StatusOK, gin.H{
				"status": "clean",
			})
		}
	})

	fmt.Println("Rule Engine running on :5000")
	r.Run(":5000")
}
